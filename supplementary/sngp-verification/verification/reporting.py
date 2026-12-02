"""Write human-readable measurements and a supplementary LaTeX table."""

import csv
import math


TABLE_CHECKS = {
    "Observed-direction variance",
    "Unobserved-direction variance",
    "Variance versus independent linear solve (max error)",
    "Frozen-weight precision reconstruction (max error)",
    "Parameter change during precision reconstruction",
    "Precision change after actual validation API",
    "Precision change after actual test API",
    "Effective spectral norm after 20 one-step calls",
}


def latex_number(value):
    if value == 0:
        return "0"
    if abs(value) >= 1e-3:
        return f"{value:.7g}"
    exponent = math.floor(math.log10(abs(value)))
    coefficient = value / 10**exponent
    return rf"{coefficient:.3g}\times10^{{{exponent}}}"


def write_reports(output, rows, summary):
    with (output / "numerical_checks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "numerical_checks.log").open("w") as handle:
        for row in rows:
            handle.write(
                f"{row['status']}: {row['check']} | observed={row['observed']:.17g} | "
                f"reference={row['reference']:.17g} | abs_error={row['absolute_error']:.17g} | "
                f"atol={row['absolute_tolerance']:.17g}\n"
            )
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{CPU numerical checks on synthetic inputs using the included SNGP routines. These checks do not reproduce historical XRD results.}",
        r"\label{tab:sngp_cpu_verification}",
        r"\begin{tabular}{lrrrrl}",
        r"\hline",
        r"Check & Observed & Reference & Absolute error & Tolerance & Status \\",
        r"\hline",
    ]
    for row in rows:
        if row["check"] not in TABLE_CHECKS:
            continue
        name = row["check"].replace(" (max error)", " (max. difference)")
        numbers = [latex_number(row[key]) for key in
                   ("observed", "reference", "absolute_error", "absolute_tolerance")]
        lines.append(name + " & " + " & ".join(f"${number}$" for number in numbers)
                     + " & " + row["status"] + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    (output / "cpu_verification_table.tex").write_text("\n".join(lines) + "\n")
    notes = [
        "# CPU verification results", "",
        f"Status: **{summary['status']}**.", "",
        f"Existing tests: {summary['existing_unit_tests']['tests']}; "
        f"failures: {summary['existing_unit_tests']['failures']}; "
        f"errors: {summary['existing_unit_tests']['errors']}.",
        f"Recorded numerical/bookkeeping checks: {summary['measured_checks_passed']}/{len(rows)} passed.", "",
        "| Check | Observed | Reference | Absolute error | Tolerance | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["check"] in TABLE_CHECKS:
            notes.append(
                f"| {row['check']} | {row['observed']:.8g} | {row['reference']:.8g} | "
                f"{row['absolute_error']:.3g} | {row['absolute_tolerance']:.3g} | {row['status']} |"
            )
    notes.extend(["", "## Scope", ""] + ["- " + line for line in summary["limitations"]])
    (output / "SUMMARY.md").write_text("\n".join(notes) + "\n")
