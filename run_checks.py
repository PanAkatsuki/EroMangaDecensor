"""Run offline regression scripts with isolated temporary preferences."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TESTS = """flat_decision flat_verdict flat_feedback flat_guided flat_fringe flat_tracks flat_scanlines flat_paper_edge flat_fit flat_tiers flat_bridge flat_single flat_contour flat_compact flat_compact_halo flat_optics3 flat_meter3 flat_fill3 restoration3 flat_workflow3 color_workflow3 diagnostics3 clear_page multi_select context collect_context plan_v2 flat_v2 flat_seam flat_adaptive flat_review flat_local flat_corners flat_strokes flat_short flat_continuity flat_profile flat_gradient color_v2 adaptive_border locales small_tone narrow_tone color_small foreground color_response color_inspector color_detail draft_scan color color_modes initial_edge polygon_initial mixed_rim screened_rim chroma sampling contour_rim rotation_menu manual_pick duplicate selection modular menus release migration modes noisy_paper white surface library frames lite phase_screen phase_regular sparse_phase seven_stages page_screen phase_match phase_local rim_local rim_residual transmission transmission_steps side_response edge_optics weak_screen small_grid tone_rim soft_rim dark_rim line_screen balance_rim compact_rim pixel_inspector edge_inspector step_preview pale_rim narrow_rim paper_rim mixed_paper near_corner narrow_screen strip_edge paper_span paper_halo mild_halo paired_rim local_band fallback_paper compact_paper thin_strip micro_strip strip_phase strip_texture phase_gaps gradient_rim phase_rim phase_response segment_rim continuous inverse_guards local_guards inner import smart_validation""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tests", nargs="*", help="Names without test_ or .py")
    parser.add_argument("--exe", type=Path, help="Run the release check against a packaged executable")
    args = parser.parse_args()
    if args.exe:
        if not args.exe.is_file():
            parser.error("Executable not found")
        if args.tests and "release" not in args.tests:
            parser.error("--exe requires the release check")
        if not args.tests:
            args.tests = ["release"]
    unknown = set(args.tests) - set(TESTS)
    if unknown:
        parser.error("Unknown tests: " + ", ".join(sorted(unknown)))
    failed = []
    for name in args.tests or TESTS:
        print(f"Running {name}", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, LOCALAPPDATA=folder, PYTHONUTF8="1",
                       MANGADECENSOR_PREFS_DIR=str(Path(folder)/"prefs"))
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
            command = [sys.executable, ROOT / "tests" / f"test_{name}.py"]
            if args.exe and name == "release":
                command.append(args.exe.resolve())
            result = subprocess.run(command, cwd=ROOT, env=env)
            if result.returncode:
                failed.append(name)
    if failed:
        raise SystemExit("Failed tests: " + ", ".join(failed))
    print("All selected checks passed.")


if __name__ == "__main__":
    main()
