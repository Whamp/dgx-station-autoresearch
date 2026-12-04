import NumericalWitness

namespace Server60.Whole.Witness

theorem decode_finite_input_counterexample :
    check (include_str "gate-whole.ptx") = .ok () := by native_decide

theorem paired_finite_input_counterexample :
    check (include_str "paired-whole.ptx") = .ok () := by native_decide

theorem verify_finite_input_counterexample :
    check (include_str "verify-whole.ptx") = .ok () := by native_decide

end Server60.Whole.Witness
