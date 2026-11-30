//! Non-alt-screen `ratatui` inline UI components for the `ds` CLI:
//! - Live phase-by-phase startup timer counting up elapsed seconds per phase
//! - Clean inline banners, streaming `<think>` + answer renderer, and metrics strip

use std::collections::{HashSet, VecDeque};
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::cache::CacheUsage;
use crossterm::style::{Attribute, Color as CtColor, ResetColor, SetAttribute, SetForegroundColor};
use ds_engine::{EngineMetrics, RequestStats};
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph, Sparkline};
use ratatui::{Terminal, TerminalOptions, Viewport};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

struct PhaseEntry {
    label: String,
    started_at: Instant,
    elapsed_done: Option<Duration>,
}

struct StartupState {
    title: String,
    subtitle: String,
    started_at: Instant,
    phases: Vec<PhaseEntry>,
    done: bool,
    failed: Option<String>,
}

/// Live inline `ratatui` startup tracker that counts up elapsed seconds for every phase
/// without entering the alternate screen.
pub struct StartupSequence {
    state: Arc<Mutex<StartupState>>,
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    is_tty: bool,
}

impl StartupSequence {
    pub fn start(title: impl Into<String>, subtitle: impl Into<String>) -> Self {
        // Avoid fighting tracing logs over stderr cursor positioning when RUST_LOG is enabled.
        let is_tty = io::stderr().is_terminal() && std::env::var_os("RUST_LOG").is_none();
        let state = Arc::new(Mutex::new(StartupState {
            title: title.into(),
            subtitle: subtitle.into(),
            started_at: Instant::now(),
            phases: Vec::new(),
            done: false,
            failed: None,
        }));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let handle = if is_tty {
            let st = Arc::clone(&state);
            let stop = Arc::clone(&stop_flag);
            Some(thread::spawn(move || {
                let backend = CrosstermBackend::new(io::stderr());
                let Ok(mut terminal) = Terminal::with_options(
                    backend,
                    TerminalOptions {
                        viewport: Viewport::Inline(14),
                    },
                ) else {
                    return;
                };
                let mut tick: usize = 0;
                loop {
                    let is_stopping = stop.load(Ordering::Relaxed);
                    {
                        let guard = st.lock();
                        let _ = draw_startup(&mut terminal, &guard, tick);
                    }
                    if is_stopping {
                        break;
                    }
                    tick = tick.wrapping_add(1);
                    thread::sleep(Duration::from_millis(80));
                }
                let last_row = terminal.get_frame().area().bottom().saturating_sub(1);
                let _ = crossterm::execute!(
                    io::stderr(),
                    crossterm::cursor::MoveTo(0, last_row),
                    crossterm::cursor::Show
                );
                // Advance off the bottom border row + leave one blank line before the next card.
                let _ = writeln!(io::stderr());
                let _ = writeln!(io::stderr());
            }))
        } else {
            let guard = state.lock();
            let _ = writeln!(io::stderr(), "◆ {} — {}", guard.title, guard.subtitle);
            None
        };

        Self {
            state,
            stop_flag,
            handle,
            is_tty,
        }
    }

    /// Advance to a new named phase, sealing the previous phase's elapsed seconds.
    pub fn phase(&self, label: impl Into<String>) {
        let label = label.into();
        let now = Instant::now();
        let mut guard = self.state.lock();
        if let Some(prev) = guard.phases.last_mut() {
            if prev.elapsed_done.is_none() {
                prev.elapsed_done = Some(now.duration_since(prev.started_at));
                if !self.is_tty {
                    let _ = writeln!(
                        io::stderr(),
                        "  ✓ {:>5.1}s  {}",
                        prev.elapsed_done.unwrap().as_secs_f64(),
                        prev.label
                    );
                }
            }
        }
        guard.phases.push(PhaseEntry {
            label,
            started_at: now,
            elapsed_done: None,
        });
    }

    /// Complete the startup sequence cleanly and return total elapsed seconds.
    pub fn finish(mut self, ready_note: Option<&str>) -> f64 {
        let now = Instant::now();
        let total = {
            let mut guard = self.state.lock();
            if let Some(prev) = guard.phases.last_mut() {
                if prev.elapsed_done.is_none() {
                    prev.elapsed_done = Some(now.duration_since(prev.started_at));
                    if !self.is_tty {
                        let _ = writeln!(
                            io::stderr(),
                            "  ✓ {:>5.1}s  {}",
                            prev.elapsed_done.unwrap().as_secs_f64(),
                            prev.label
                        );
                    }
                }
            }
            if let Some(note) = ready_note {
                guard.subtitle = note.to_string();
            }
            guard.done = true;
            now.duration_since(guard.started_at).as_secs_f64()
        };
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if !self.is_tty {
            let _ = writeln!(io::stderr(), "  ◆ ready in {:.1}s\n", total);
        }
        total
    }

    pub fn fail(mut self, err: &str) {
        let now = Instant::now();
        {
            let mut guard = self.state.lock();
            if let Some(prev) = guard.phases.last_mut() {
                if prev.elapsed_done.is_none() {
                    prev.elapsed_done = Some(now.duration_since(prev.started_at));
                }
            }
            guard.failed = Some(err.to_string());
        }
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for StartupSequence {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn draw_startup(
    terminal: &mut Terminal<CrosstermBackend<io::Stderr>>,
    st: &StartupState,
    tick: usize,
) -> io::Result<()> {
    terminal.draw(|frame| {
        let area = frame.area();
        let border_color = if st.failed.is_some() {
            Color::LightRed
        } else if st.done {
            Color::LightGreen
        } else {
            Color::Cyan
        };

        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(border_color))
            .padding(Padding::horizontal(1))
            .title(Span::styled(
                format!(" ◆ {} ", st.title),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .title_bottom(Line::from(vec![
                Span::styled(" total ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    format!("{:.1}s ", st.started_at.elapsed().as_secs_f64()),
                    Style::default()
                        .fg(border_color)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));

        let inner = block.inner(area);
        frame.render_widget(block, area);

        let chunks = Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).split(inner);

        let sub = Paragraph::new(Line::from(vec![Span::styled(
            st.subtitle.as_str(),
            Style::default().fg(Color::Gray),
        )]));
        frame.render_widget(sub, chunks[0]);

        let max_rows = chunks[1].height as usize;
        let start_idx = st.phases.len().saturating_sub(max_rows);
        let mut lines = Vec::with_capacity(max_rows);
        for phase in &st.phases[start_idx..] {
            if let Some(done_dur) = phase.elapsed_done {
                lines.push(Line::from(vec![
                    Span::styled(
                        "✓ ",
                        Style::default()
                            .fg(Color::LightGreen)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:>5.1}s  ", done_dur.as_secs_f64()),
                        Style::default().fg(Color::Green),
                    ),
                    Span::styled(phase.label.as_str(), Style::default().fg(Color::DarkGray)),
                ]));
            } else {
                let spin = SPINNER[tick % SPINNER.len()];
                let sec = phase.started_at.elapsed().as_secs_f64();
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("{spin} "),
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{sec:>5.1}s  "),
                        Style::default()
                            .fg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        phase.label.as_str(),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
        }
        if let Some(ref err) = st.failed {
            lines.push(Line::from(vec![
                Span::styled(
                    "✗ ",
                    Style::default()
                        .fg(Color::LightRed)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(err.as_str(), Style::default().fg(Color::LightRed)),
            ]));
        }

        frame.render_widget(Paragraph::new(lines), chunks[1]);
    })?;
    Ok(())
}

/// Render a sleek inline `ratatui` header card for `ds chat` or `ds serve` (stays in scrollback!).
pub fn print_inline_banner(title: &str, lines_in: Vec<(String, String)>, accent: Color) {
    if !io::stderr().is_terminal() || std::env::var_os("RUST_LOG").is_some() {
        let _ = writeln!(io::stderr(), "◆ {title}");
        for (k, v) in lines_in {
            let _ = writeln!(io::stderr(), "  {k}: {v}");
        }
        return;
    }
    let h = (lines_in.len() as u16 + 2).max(4);
    let backend = CrosstermBackend::new(io::stderr());
    if let Ok(mut terminal) = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(h),
        },
    ) {
        let _ = terminal.draw(|frame| {
            let block = Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(accent))
                .padding(Padding::horizontal(1))
                .title(Span::styled(
                    format!(" ◆ {title} "),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ));
            let text_lines: Vec<Line> = lines_in
                .iter()
                .map(|(k, v)| {
                    Line::from(vec![
                        Span::styled(format!("{k:<11} "), Style::default().fg(Color::DarkGray)),
                        Span::styled(v.as_str(), Style::default().fg(Color::White)),
                    ])
                })
                .collect();
            frame.render_widget(Paragraph::new(text_lines).block(block), frame.area());
        });
        let last_row = terminal.get_frame().area().bottom().saturating_sub(1);
        let _ = crossterm::execute!(
            io::stderr(),
            crossterm::cursor::MoveTo(0, last_row),
            crossterm::cursor::Show
        );
        let _ = writeln!(io::stderr());
        let _ = writeln!(io::stderr());
    }
}

#[derive(Clone, Copy)]
struct ReqEvent {
    at: Instant,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    elapsed_ms: f64,
    conc_at_finish: usize,
    session_key: u64,
}

#[derive(Clone, Copy, Default)]
struct SecBucket {
    epoch_sec: u64,
    reqs: u64,
    output_tokens: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    peak_conc: u64,
}

/// Live inline `ratatui` stats panel for `ds serve` with multi-horizon summaries (`1m`, `5m`,
/// `15m`, `all`) and 60-second sparkline histograms for requests, throughput, cache hit rate,
/// and concurrency.
pub struct ServeStatsPanel {
    terminal: Option<Terminal<CrosstermBackend<io::Stderr>>>,
    metrics: Arc<EngineMetrics>,
    started_at: Instant,
    is_tty: bool,
    rust_log_set: bool,
    // Timestamped events retained up to 15 minutes for exact sliding windows
    events: VecDeque<ReqEvent>,
    // 60 one-second buckets for live sparkline histograms
    sec_buckets: VecDeque<SecBucket>,
    // Lifetime totals ("all" horizon)
    all_reqs: u64,
    all_in_tokens: u64,
    all_out_tokens: u64,
    all_cached_tokens: u64,
    all_elapsed_ms_sum: f64,
    all_peak_conc: usize,
    all_sessions: HashSet<u64>,
    all_dspark_steps: u64,
    all_dspark_accepted: u64,
}

impl ServeStatsPanel {
    const SPARK_SECS: usize = 60;
    const PANEL_HEIGHT: u16 = 14;

    pub fn new(metrics: Arc<EngineMetrics>) -> Self {
        let rust_log_set = std::env::var_os("RUST_LOG").is_some();
        let is_tty = io::stderr().is_terminal() && !rust_log_set;
        let terminal = if is_tty {
            let backend = CrosstermBackend::new(io::stderr());
            Terminal::with_options(
                backend,
                TerminalOptions {
                    viewport: Viewport::Inline(Self::PANEL_HEIGHT),
                },
            )
            .ok()
        } else {
            None
        };
        let mut sec_buckets = VecDeque::with_capacity(Self::SPARK_SECS);
        for _ in 0..Self::SPARK_SECS {
            sec_buckets.push_back(SecBucket::default());
        }
        let mut panel = Self {
            terminal,
            metrics,
            started_at: Instant::now(),
            is_tty,
            rust_log_set,
            events: VecDeque::with_capacity(256),
            sec_buckets,
            all_reqs: 0,
            all_in_tokens: 0,
            all_out_tokens: 0,
            all_cached_tokens: 0,
            all_elapsed_ms_sum: 0.0,
            all_peak_conc: 0,
            all_sessions: HashSet::new(),
            all_dspark_steps: 0,
            all_dspark_accepted: 0,
        };
        panel.redraw();
        panel
    }

    fn current_sec(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    fn advance_buckets(&mut self, now_sec: u64, live_conc: usize) {
        if let Some(back) = self.sec_buckets.back() {
            if now_sec > back.epoch_sec {
                let delta = (now_sec - back.epoch_sec).min(Self::SPARK_SECS as u64);
                let start = now_sec.saturating_sub(delta) + 1;
                for s in start..=now_sec {
                    if self.sec_buckets.len() == Self::SPARK_SECS {
                        self.sec_buckets.pop_front();
                    }
                    self.sec_buckets.push_back(SecBucket {
                        epoch_sec: s,
                        peak_conc: live_conc as u64,
                        ..Default::default()
                    });
                }
            } else if let Some(cur) = self.sec_buckets.back_mut() {
                cur.peak_conc = cur.peak_conc.max(live_conc as u64);
            }
        }
        let cutoff = Instant::now()
            .checked_sub(Duration::from_secs(15 * 60))
            .unwrap_or(self.started_at);
        while let Some(front) = self.events.front() {
            if front.at < cutoff {
                self.events.pop_front();
            } else {
                break;
            }
        }
    }

    /// Periodic 1 Hz tick: advances sparklines & samples live scheduler concurrency / KV usage.
    pub fn tick(&mut self) {
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiting = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let live_conc = running + waiting;
        if live_conc > self.all_peak_conc {
            self.all_peak_conc = live_conc;
        }
        let now_sec = self.current_sec();
        self.advance_buckets(now_sec, live_conc);
        if self.is_tty {
            self.redraw();
        }
    }

    /// Record a completed request and redraw immediately.
    pub fn record(&mut self, stats: RequestStats) {
        let now = Instant::now();
        let now_sec = self.current_sec();
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiting = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let conc_now = (running + waiting).max(1);
        if conc_now > self.all_peak_conc {
            self.all_peak_conc = conc_now;
        }
        self.advance_buckets(now_sec, conc_now);

        // Distinguish sessions by cached-prefix bucket / request stream signature
        let session_key = if stats.cached_tokens > 0 {
            (stats.cached_tokens as u64) << 1 | 1
        } else {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in stats.request_id.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h & !1
        };

        self.all_reqs += 1;
        self.all_in_tokens += stats.prompt_tokens as u64;
        self.all_out_tokens += stats.output_tokens as u64;
        self.all_cached_tokens += stats.cached_tokens.min(stats.prompt_tokens) as u64;
        self.all_elapsed_ms_sum += stats.elapsed_ms;
        self.all_dspark_steps += stats.dspark_steps as u64;
        self.all_dspark_accepted += stats.dspark_accepted as u64;
        self.all_sessions.insert(session_key);

        self.events.push_back(ReqEvent {
            at: now,
            prompt_tokens: stats.prompt_tokens,
            cached_tokens: stats.cached_tokens.min(stats.prompt_tokens),
            output_tokens: stats.output_tokens,
            elapsed_ms: stats.elapsed_ms,
            conc_at_finish: conc_now,
            session_key,
        });

        if let Some(cur) = self.sec_buckets.back_mut() {
            cur.reqs += 1;
            cur.output_tokens += stats.output_tokens as u64;
            cur.prompt_tokens += stats.prompt_tokens as u64;
            cur.cached_tokens += stats.cached_tokens.min(stats.prompt_tokens) as u64;
            cur.peak_conc = cur.peak_conc.max(conc_now as u64);
        }

        if !self.is_tty {
            if !self.rust_log_set {
                let hit_pct = if stats.prompt_tokens > 0 {
                    100.0 * stats.cached_tokens as f64 / stats.prompt_tokens as f64
                } else {
                    0.0
                };
                let tps = if stats.elapsed_ms > 0.0 {
                    stats.output_tokens as f64 / (stats.elapsed_ms / 1000.0)
                } else {
                    0.0
                };
                let _ = writeln!(
                    io::stderr(),
                    "  ✓ {} in={} cached={} ({:.0}%) out={} tps={:.1} lat={:.0}ms",
                    short_req_id(&stats.request_id),
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    hit_pct,
                    stats.output_tokens,
                    tps,
                    stats.elapsed_ms,
                );
            }
            return;
        }
        self.redraw();
    }

    fn window_row(&self, label: &str, dur: Option<Duration>) -> Line<'static> {
        let now = Instant::now();
        let (reqs, in_tok, out_tok, cached_tok, lat_sum, peak_c, sessions, span_s) = match dur {
            Some(d) => {
                let cutoff = now.checked_sub(d).unwrap_or(self.started_at);
                let mut reqs = 0u64;
                let mut in_tok = 0u64;
                let mut out_tok = 0u64;
                let mut cached_tok = 0u64;
                let mut lat_sum = 0.0f64;
                let mut peak_c = 0usize;
                let mut sess = HashSet::new();
                for e in &self.events {
                    if e.at >= cutoff {
                        reqs += 1;
                        in_tok += e.prompt_tokens as u64;
                        out_tok += e.output_tokens as u64;
                        cached_tok += e.cached_tokens as u64;
                        lat_sum += e.elapsed_ms;
                        peak_c = peak_c.max(e.conc_at_finish);
                        sess.insert(e.session_key);
                    }
                }
                let elapsed = self.started_at.elapsed().as_secs_f64().min(d.as_secs_f64()).max(1.0);
                (reqs, in_tok, out_tok, cached_tok, lat_sum, peak_c, sess.len(), elapsed)
            }
            None => (
                self.all_reqs,
                self.all_in_tokens,
                self.all_out_tokens,
                self.all_cached_tokens,
                self.all_elapsed_ms_sum,
                self.all_peak_conc,
                self.all_sessions.len(),
                self.started_at.elapsed().as_secs_f64().max(1.0),
            ),
        };

        let out_tps = out_tok as f64 / span_s;
        let hit_pct = if in_tok > 0 {
            100.0 * cached_tok as f64 / in_tok as f64
        } else {
            0.0
        };
        let avg_lat_ms = if reqs > 0 { lat_sum / reqs as f64 } else { 0.0 };
        let hit_color = if in_tok == 0 {
            Color::DarkGray
        } else if hit_pct >= 60.0 {
            Color::LightGreen
        } else if hit_pct >= 20.0 {
            Color::LightCyan
        } else {
            Color::Yellow
        };

        Line::from(vec![
            Span::styled(
                format!("{label:<4} "),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("{reqs:>6} "), Style::default().fg(Color::White)),
            Span::styled(
                format!("{:>8} ", fmt_compact(in_tok)),
                Style::default().fg(Color::Gray),
            ),
            Span::styled(
                format!("{:>8} ", fmt_compact(out_tok)),
                Style::default().fg(Color::White),
            ),
            Span::styled(
                format!("{out_tps:>7.1} "),
                Style::default().fg(Color::LightGreen),
            ),
            Span::styled(
                format!("{hit_pct:>6.1}% "),
                Style::default().fg(hit_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("{sessions:>5} "), Style::default().fg(Color::Gray)),
            Span::styled(format!("{peak_c:>5} "), Style::default().fg(Color::LightCyan)),
            Span::styled(
                format!("{:>7}", fmt_ms(avg_lat_ms)),
                Style::default().fg(Color::DarkGray),
            ),
        ])
    }

    fn redraw(&mut self) {
        if self.terminal.is_none() {
            return;
        }
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiting = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let kv_used = self.metrics.kv_blocks_used.load(Ordering::Relaxed);
        let kv_total = self.metrics.kv_blocks_total.load(Ordering::Relaxed);
        let kv_pct = if kv_total > 0 {
            100.0 * kv_used as f64 / kv_total as f64
        } else {
            0.0
        };
        let snapshots = self.metrics.prefix_cache_snapshots.load(Ordering::Relaxed);
        let spec_avg = if self.all_dspark_steps > 0 {
            Some((self.all_dspark_steps + self.all_dspark_accepted) as f64 / self.all_dspark_steps as f64)
        } else {
            None
        };
        let uptime_s = self.started_at.elapsed().as_secs();

        let row_1m = self.window_row("1m", Some(Duration::from_secs(60)));
        let row_5m = self.window_row("5m", Some(Duration::from_secs(5 * 60)));
        let row_15m = self.window_row("15m", Some(Duration::from_secs(15 * 60)));
        let row_all = self.window_row("all", None);

        let req_series: Vec<u64> = self.sec_buckets.iter().map(|b| b.reqs).collect();
        let out_series: Vec<u64> = self.sec_buckets.iter().map(|b| b.output_tokens).collect();
        let hit_series: Vec<u64> = self
            .sec_buckets
            .iter()
            .map(|b| {
                if b.prompt_tokens > 0 {
                    ((b.cached_tokens * 100) / b.prompt_tokens).min(100)
                } else {
                    0
                }
            })
            .collect();
        let conc_series: Vec<u64> = self.sec_buckets.iter().map(|b| b.peak_conc).collect();

        let req_max = req_series.iter().copied().max().unwrap_or(0);
        let out_max = out_series.iter().copied().max().unwrap_or(0);
        let conc_max = conc_series.iter().copied().max().unwrap_or(0);
        let all_peak_conc = self.all_peak_conc;
        let all_sessions_cnt = self.all_sessions.len();

        let Some(ref mut terminal) = self.terminal else {
            return;
        };

        let _ = terminal.draw(|frame| {
            let area = frame.area();
            let bottom_summary = format!(
                " up {} · /metrics ready · Ctrl+C to stop ",
                fmt_uptime(uptime_s)
            );
            let block = Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .padding(Padding::horizontal(1))
                .title(Span::styled(
                    " ◆ Live Server Stats ",
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ))
                .title_bottom(Span::styled(
                    bottom_summary,
                    Style::default().fg(Color::DarkGray),
                ));

            let inner = block.inner(area);
            frame.render_widget(block, area);

            let rows = Layout::vertical([
                Constraint::Length(1), // live status bar
                Constraint::Length(1), // table header
                Constraint::Length(4), // 1m / 5m / 15m / all
                Constraint::Length(1), // blank spacer
                Constraint::Length(2), // top sparklines (reqs/s + out tok/s)
                Constraint::Length(2), // bottom sparklines (cache hit % + concurrency)
            ])
            .split(inner);

            // 1. Live concurrency / sessions / KV / DSpark strip
            let mut status_spans = vec![
                Span::styled("running ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    format!("{running}"),
                    Style::default()
                        .fg(if running > 0 {
                            Color::LightGreen
                        } else {
                            Color::Gray
                        })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("  waiting ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    format!("{waiting}"),
                    Style::default().fg(if waiting > 0 {
                        Color::Yellow
                    } else {
                        Color::Gray
                    }),
                ),
                Span::styled("  peak ", Style::default().fg(Color::DarkGray)),
                Span::styled(format!("{all_peak_conc}"), Style::default().fg(Color::LightCyan)),
                Span::styled("  sessions ", Style::default().fg(Color::DarkGray)),
                Span::styled(format!("{all_sessions_cnt}"), Style::default().fg(Color::White)),
                Span::styled("  kv ", Style::default().fg(Color::DarkGray)),
                Span::styled(format!("{kv_pct:.1}%"), Style::default().fg(Color::White)),
                Span::styled("  snaps ", Style::default().fg(Color::DarkGray)),
                Span::styled(format!("{snapshots}"), Style::default().fg(Color::Gray)),
            ];
            if let Some(avg) = spec_avg {
                status_spans.push(Span::styled("  spec ", Style::default().fg(Color::DarkGray)));
                status_spans.push(Span::styled(
                    format!("{avg:.2} tok/step"),
                    Style::default()
                        .fg(Color::LightGreen)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            frame.render_widget(Paragraph::new(Line::from(status_spans)), rows[0]);

            // 2. Multi-horizon table header + rows
            let hdr = Line::from(vec![Span::styled(
                format!(
                    "{:<4} {:>6} {:>8} {:>8} {:>7} {:>7} {:>5} {:>5} {:>7}",
                    "WIN", "REQS", "IN TOK", "OUT TOK", "OUT/S", "CACHE%", "SESS", "PEAKC", "AVGLAT"
                ),
                Style::default()
                    .fg(Color::DarkGray)
                    .add_modifier(Modifier::BOLD),
            )]);
            frame.render_widget(Paragraph::new(hdr), rows[1]);
            frame.render_widget(
                Paragraph::new(vec![row_1m, row_5m, row_15m, row_all]),
                rows[2],
            );

            // 3. 2x2 Sparkline histograms (last 60s)
            let top_cols = Layout::horizontal([
                Constraint::Percentage(50),
                Constraint::Length(2),
                Constraint::Percentage(50),
            ])
            .split(rows[4]);
            let bot_cols = Layout::horizontal([
                Constraint::Percentage(50),
                Constraint::Length(2),
                Constraint::Percentage(50),
            ])
            .split(rows[5]);

            render_labeled_sparkline(
                frame,
                top_cols[0],
                &format!("reqs/s (60s · peak {req_max})"),
                &req_series,
                req_max.max(1),
                Color::LightCyan,
            );
            render_labeled_sparkline(
                frame,
                top_cols[2],
                &format!("out tok/s (60s · peak {out_max})"),
                &out_series,
                out_max.max(1),
                Color::LightGreen,
            );
            render_labeled_sparkline(
                frame,
                bot_cols[0],
                "cache hit % (60s · 0-100%)",
                &hit_series,
                100,
                Color::Yellow,
            );
            render_labeled_sparkline(
                frame,
                bot_cols[2],
                &format!("concurrency (60s · peak {conc_max})"),
                &conc_series,
                conc_max.max(1),
                Color::Magenta,
            );
        });
    }
}

impl Drop for ServeStatsPanel {
    fn drop(&mut self) {
        if let Some(ref mut terminal) = self.terminal {
            let last_row = terminal.get_frame().area().bottom().saturating_sub(1);
            let _ = crossterm::execute!(
                io::stderr(),
                crossterm::cursor::MoveTo(0, last_row),
                crossterm::cursor::Show
            );
            let _ = writeln!(io::stderr());
        }
    }
}

fn render_labeled_sparkline(
    frame: &mut ratatui::Frame,
    area: ratatui::layout::Rect,
    label: &str,
    data: &[u64],
    max_val: u64,
    color: Color,
) {
    let chunks = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            label,
            Style::default().fg(Color::DarkGray),
        ))),
        chunks[0],
    );
    // Right-align the most recent `width` seconds so the sparkline always fits any terminal width
    let w = chunks[1].width as usize;
    let slice = if data.len() > w {
        &data[data.len() - w..]
    } else {
        data
    };
    let spark = Sparkline::default()
        .data(slice)
        .max(max_val)
        .style(Style::default().fg(color));
    frame.render_widget(spark, chunks[1]);
}

fn fmt_compact(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms <= 0.0 {
        "—".to_string()
    } else if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

fn fmt_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

fn short_req_id(id: &str) -> String {
    let trimmed = id
        .strip_prefix("resp_")
        .or_else(|| id.strip_prefix("chatcmpl-"))
        .unwrap_or(id);
    if trimmed.len() <= 12 {
        trimmed.to_string()
    } else {
        format!("{}…", &trimmed[..11])
    }
}

/// Pure `State`/`Event`/`Effect`/`step` machine for `StreamPrinter`, formally verified
/// against `specs/StreamPrinter.tla` via `everystate` (`NoFormatViolation`,
/// `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`).
pub mod printer_fsm {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PrinterPhase {
        Idle,
        Thinking,
        Answering,
        Finished,
    }

    impl PrinterPhase {
        #[cfg(test)]
        pub fn as_tla_str(self) -> &'static str {
            match self {
                Self::Idle => "idle",
                Self::Thinking => "thinking",
                Self::Answering => "answering",
                Self::Finished => "finished",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PrinterState {
        pub phase: PrinterPhase,
        pub rail_open: bool,
        pub ever_opened_rail: bool,
        pub at_line_start: bool,
        pub show_thinking: bool,
    }

    impl PrinterState {
        pub fn new(show_thinking: bool) -> Self {
            Self {
                phase: PrinterPhase::Idle,
                rail_open: false,
                ever_opened_rail: false,
                at_line_start: true,
                show_thinking,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PrinterEvent<'a> {
        PushReasoning(&'a str),
        FinishReasoning,
        PushText(&'a str),
        Finish,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PrinterEffect {
        OpenThinkingRail,
        WriteThinkingChunk { text: String, started_at_line_start: bool },
        CloseThinkingRail { needs_leading_newline: bool },
        WriteAnswerText(String),
        WriteFooter,
    }

    /// Pure deterministic transition matching `specs/StreamPrinter.tla`.
    pub fn step(mut state: PrinterState, event: PrinterEvent<'_>) -> (PrinterState, Vec<PrinterEffect>) {
        let mut effects = Vec::new();
        if state.phase == PrinterPhase::Finished {
            return (state, effects);
        }
        match event {
            PrinterEvent::PushReasoning(delta) => {
                if delta.is_empty() || !state.show_thinking {
                    return (state, effects);
                }
                if !state.rail_open {
                    state.rail_open = true;
                    state.ever_opened_rail = true;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::OpenThinkingRail);
                }
                let started_at_line_start = state.at_line_start;
                for ch in delta.chars() {
                    state.at_line_start = ch == '\n';
                }
                state.phase = PrinterPhase::Thinking;
                effects.push(PrinterEffect::WriteThinkingChunk {
                    text: delta.to_string(),
                    started_at_line_start,
                });
            }
            PrinterEvent::FinishReasoning => {
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
            }
            PrinterEvent::PushText(delta) => {
                if delta.is_empty() {
                    return (state, effects);
                }
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
                state.phase = PrinterPhase::Answering;
                effects.push(PrinterEffect::WriteAnswerText(delta.to_string()));
            }
            PrinterEvent::Finish => {
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
                state.phase = PrinterPhase::Finished;
                effects.push(PrinterEffect::WriteFooter);
            }
        }
        (state, effects)
    }
}

/// Non-alt-screen streaming output printer with styled `<think>` rail and crisp answer text.
pub struct StreamPrinter {
    fsm: printer_fsm::PrinterState,
    started_at: Instant,
    first_token_at: Option<Instant>,
    pub output_tokens: usize,
}

impl StreamPrinter {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            fsm: printer_fsm::PrinterState::new(show_thinking),
            started_at: Instant::now(),
            first_token_at: None,
            output_tokens: 0,
        }
    }

    pub fn print_header(&self, subtitle: &str) {
        let mut out = io::stdout();
        let _ = write!(
            out,
            "{}{}◆ DeepSeek-V4.1-Flash{} {}· {}{}\n",
            SetForegroundColor(CtColor::Cyan),
            SetAttribute(Attribute::Bold),
            ResetColor,
            SetForegroundColor(CtColor::DarkGrey),
            subtitle,
            ResetColor
        );
        let _ = out.flush();
    }

    fn perform_effects(&self, effects: Vec<printer_fsm::PrinterEffect>) {
        if effects.is_empty() {
            return;
        }
        let mut out = io::stdout();
        for eff in effects {
            match eff {
                printer_fsm::PrinterEffect::OpenThinkingRail => {
                    let _ = write!(
                        out,
                        "{}┌─ thinking{}\n",
                        SetForegroundColor(CtColor::DarkCyan),
                        ResetColor
                    );
                }
                printer_fsm::PrinterEffect::WriteThinkingChunk {
                    text,
                    started_at_line_start,
                } => {
                    let _ = write!(
                        out,
                        "{}{}",
                        SetForegroundColor(CtColor::DarkGrey),
                        SetAttribute(Attribute::Italic)
                    );
                    let mut at_start = started_at_line_start;
                    for ch in text.chars() {
                        if at_start {
                            let _ = write!(
                                out,
                                "{}{}│ {}{}",
                                SetAttribute(Attribute::Reset),
                                SetForegroundColor(CtColor::DarkCyan),
                                SetForegroundColor(CtColor::DarkGrey),
                                SetAttribute(Attribute::Italic)
                            );
                            at_start = false;
                        }
                        let _ = write!(out, "{ch}");
                        if ch == '\n' {
                            at_start = true;
                        }
                    }
                    let _ = write!(out, "{}", SetAttribute(Attribute::Reset));
                }
                printer_fsm::PrinterEffect::CloseThinkingRail {
                    needs_leading_newline,
                } => {
                    if needs_leading_newline {
                        let _ = writeln!(out);
                    }
                    let _ = write!(
                        out,
                        "{}└─{}\n",
                        SetForegroundColor(CtColor::DarkCyan),
                        ResetColor
                    );
                }
                printer_fsm::PrinterEffect::WriteAnswerText(delta) => {
                    let _ = write!(out, "{delta}");
                }
                printer_fsm::PrinterEffect::WriteFooter => {}
            }
        }
        let _ = out.flush();
    }

    pub fn push_reasoning(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::PushReasoning(delta));
        self.fsm = next;
        self.perform_effects(effects);
    }

    pub fn finish_reasoning(&mut self) {
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::FinishReasoning);
        self.fsm = next;
        self.perform_effects(effects);
    }

    pub fn push_text(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::PushText(delta));
        self.fsm = next;
        self.perform_effects(effects);
    }

    pub fn finish(
        &mut self,
        prompt_tokens: usize,
        output_tokens: usize,
        cache: Option<CacheUsage>,
    ) {
        let (next, effects) = printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::Finish);
        self.fsm = next;
        self.perform_effects(effects);
        let total_s = self.started_at.elapsed().as_secs_f64();
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.started_at).as_secs_f64() * 1000.0)
            .unwrap_or(total_s * 1000.0);
        let decode_s = self
            .first_token_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(total_s)
            .max(1e-4);
        let out_toks = output_tokens.max(self.output_tokens);
        let tps = if out_toks > 1 {
            (out_toks - 1) as f64 / decode_s
        } else {
            out_toks as f64 / total_s.max(1e-4)
        };

        let mut out = io::stdout();
        let _ = writeln!(out);
        let cache_str = format!(
            " · {}",
            cache
                .map(CacheUsage::label)
                .unwrap_or_else(|| "cache unreported".into()),
        );
        let _ = writeln!(
            out,
            "{}⚡ {:.1} tok/s{} {}· TTFT {:.0}ms · {} out / {} in{} · {:.2}s{}",
            SetForegroundColor(CtColor::Green),
            tps,
            ResetColor,
            SetForegroundColor(CtColor::DarkGrey),
            ttft_ms,
            out_toks,
            prompt_tokens,
            cache_str,
            total_s,
            ResetColor
        );
        let _ = out.flush();
    }
}

#[cfg(test)]
mod printer_fsm_tests {
    use super::printer_fsm::*;
    use std::io::Write as _;

    #[test]
    fn reopens_second_thinking_rail_cleanly_and_closes_idempotently() {
        let s0 = PrinterState::new(true);
        let (s1, e1) = step(s0, PrinterEvent::PushReasoning("first"));
        assert!(s1.rail_open);
        assert!(matches!(e1[0], PrinterEffect::OpenThinkingRail));

        let (s2, e2) = step(s1, PrinterEvent::FinishReasoning);
        assert!(!s2.rail_open);
        assert!(matches!(
            e2.as_slice(),
            [PrinterEffect::CloseThinkingRail { needs_leading_newline: true }]
        ));

        // Second finish_reasoning is a strict no-op (no duplicate `└─`).
        let (s2b, e2b) = step(s2, PrinterEvent::FinishReasoning);
        assert!(e2b.is_empty());

        // Second thinking block MUST reopen the rail (fixes legacy `think_started` bug).
        let (s3, e3) = step(s2b, PrinterEvent::PushReasoning("second\n"));
        assert!(s3.rail_open);
        assert!(s3.at_line_start);
        assert!(matches!(e3[0], PrinterEffect::OpenThinkingRail));

        let (s4, e4) = step(s3, PrinterEvent::PushText("answer"));
        assert!(!s4.rail_open);
        assert_eq!(s4.phase, PrinterPhase::Answering);
        assert!(matches!(
            e4[0],
            PrinterEffect::CloseThinkingRail { needs_leading_newline: false }
        ));
    }

    #[test]
    fn everystate_conform_stream_printer_trace() {
        let mut s = PrinterState::new(true);
        let mut trace = Vec::new();
        let snap = |st: PrinterState| {
            serde_json::json!({
                "phase": st.phase.as_tla_str(),
                "railOpen": st.rail_open,
                "everOpenedRail": st.ever_opened_rail,
                "atLineStart": st.at_line_start,
                "showThinking": st.show_thinking,
                "violation": "none",
            })
        };
        trace.push(serde_json::json!({ "state": snap(s) }));

        let steps: &[(&str, PrinterEvent<'_>)] = &[
            ("PushReasoning", PrinterEvent::PushReasoning("step1")),
            ("PushReasoning", PrinterEvent::PushReasoning(" done\n")),
            ("FinishReasoning", PrinterEvent::FinishReasoning),
            ("PushReasoning", PrinterEvent::PushReasoning("round2")),
            ("PushText", PrinterEvent::PushText("hello")),
            ("Finish", PrinterEvent::Finish),
        ];
        for (action, ev) in steps {
            let (next, _) = step(s, *ev);
            s = next;
            trace.push(serde_json::json!({ "action": action, "state": snap(s) }));
        }

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/StreamPrinter.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-stream-printer-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

pub fn print_chat_prompt() {
    let mut out = io::stdout();
    let _ = write!(
        out,
        "\n{}{}you ❯{} ",
        SetForegroundColor(CtColor::Magenta),
        SetAttribute(Attribute::Bold),
        ResetColor
    );
    let _ = out.flush();
}
