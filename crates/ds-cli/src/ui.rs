//! Non-alt-screen `ratatui` inline UI components for the `ds` CLI:
//! - Live phase-by-phase startup timer counting up elapsed seconds per phase
//! - Clean inline banners, streaming `<think>` + answer renderer, and metrics strip

use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::cache::CacheUsage;
use crossterm::style::{Attribute, Color as CtColor, ResetColor, SetAttribute, SetForegroundColor};
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph};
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
        let is_tty = io::stderr().is_terminal();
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
                        viewport: Viewport::Inline(11),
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
            let _ = writeln!(io::stderr(), "  ◆ ready in {:.1}s", total);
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
    if !io::stderr().is_terminal() {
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
        let _ = writeln!(io::stderr());
    }
}

/// Non-alt-screen streaming output printer with styled `<think>` rail and crisp answer text.
pub struct StreamPrinter {
    in_thinking: bool,
    think_started: bool,
    think_at_line_start: bool,
    answer_started: bool,
    show_thinking: bool,
    started_at: Instant,
    first_token_at: Option<Instant>,
    pub output_tokens: usize,
}

impl StreamPrinter {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            in_thinking: false,
            think_started: false,
            think_at_line_start: true,
            answer_started: false,
            show_thinking,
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

    pub fn push_reasoning(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        if !self.show_thinking {
            return;
        }
        let mut out = io::stdout();
        if !self.think_started {
            self.think_started = true;
            self.in_thinking = true;
            self.think_at_line_start = true;
            let _ = write!(
                out,
                "{}┌─ thinking{}\n",
                SetForegroundColor(CtColor::DarkCyan),
                ResetColor
            );
        }
        let _ = write!(
            out,
            "{}{}",
            SetForegroundColor(CtColor::DarkGrey),
            SetAttribute(Attribute::Italic)
        );
        for ch in delta.chars() {
            if self.think_at_line_start {
                let _ = write!(
                    out,
                    "{}{}│ {}{}",
                    SetAttribute(Attribute::Reset),
                    SetForegroundColor(CtColor::DarkCyan),
                    SetForegroundColor(CtColor::DarkGrey),
                    SetAttribute(Attribute::Italic)
                );
                self.think_at_line_start = false;
            }
            let _ = write!(out, "{ch}");
            if ch == '\n' {
                self.think_at_line_start = true;
            }
        }
        let _ = write!(out, "{}", SetAttribute(Attribute::Reset));
        let _ = out.flush();
    }

    pub fn finish_reasoning(&mut self) {
        if self.in_thinking {
            self.in_thinking = false;
            let mut out = io::stdout();
            if !self.think_at_line_start {
                let _ = writeln!(out);
            }
            let _ = write!(
                out,
                "{}└─{}\n",
                SetForegroundColor(CtColor::DarkCyan),
                ResetColor
            );
            let _ = out.flush();
        }
    }

    pub fn push_text(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        if self.in_thinking {
            self.finish_reasoning();
        }
        self.answer_started = true;
        let mut out = io::stdout();
        let _ = write!(out, "{delta}");
        let _ = out.flush();
    }

    pub fn finish(
        &mut self,
        prompt_tokens: usize,
        output_tokens: usize,
        cache: Option<CacheUsage>,
    ) {
        if self.in_thinking {
            self.finish_reasoning();
        }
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
