
import sys
import runpy
import json
from pathlib import Path

results = []


def profiler(frame, event, result):
    if event != "return":
        return

    filename = frame.f_code.co_filename.replace("\\", "/")

    if not filename.endswith("/conseal/simulate/_optim.py"):
        return

    local = frame.f_locals

    required = {"rhos", "objective", "m", "n", "iterations"}

    if not required.issubset(local):
        return

    if result is None:
        return

    lbda = float(result)

    _, entropy = local["objective"](
        lbda=lbda,
        rhos=local["rhos"]
    )

    target_bpp = float(local["m"]) / local["n"]
    actual_bpp = float(entropy) / local["n"]

    error = abs(actual_bpp - target_bpp)

    row = {
        "target_bpp": target_bpp,
        "actual_bpp": actual_bpp,
        "absolute_error": error,
        "relative_error_percent": (
            100 * error / target_bpp
        ),
        "iterations": local["iterations"],
        "lambda": lbda
    }

    results.append(row)

    print(
        f"[PAYLOAD] target={target_bpp:.6f}, "
        f"actual={actual_bpp:.6f}, "
        f"error={error:.8f}, "
        f"iterations={local['iterations']}",
        flush=True
    )


if __name__ == "__main__":
    generator = Path(__file__).with_name(
        "generate_yenet.py"
    )

    sys.argv[0] = str(generator)

    sys.setprofile(profiler)

    try:
        runpy.run_path(
            str(generator),
            run_name="__main__"
        )
    finally:
        sys.setprofile(None)

        Path("payload_diagnostics.json").write_text(
            json.dumps(results, indent=2)
        )

        if results:
            errors = [
                r["absolute_error"]
                for r in results
            ]

            print("\n--- PAYLOAD SUMMARY ---")
            print("Checked:", len(results))
            print("Mean error:", sum(errors) / len(errors))
            print("Max error:", max(errors))
            print(
                "Outside tolerance:",
                sum(
                    r["absolute_error"]
                    > r["target_bpp"] / 1000
                    for r in results
                )
            )
        else:
            print("No optimizer calls captured.")
