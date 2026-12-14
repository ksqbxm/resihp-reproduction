"""Check the serialized worker inputs even when launch_dcu.sh is invoked directly."""

from dataclasses import asdict
import os
import sys

from .eval import compare, external, prepare, read, write


def validate(run, train, faults, world):
    run = external(run)
    if (run / "attempts").exists():
        raise FileExistsError("existing attempt")
    if read(run / "configs/soft-spec.json").get("mode") == "ckpt_components":
        from .component_run import validate_inputs
        return validate_inputs(run, train, faults, int(world))
    config, contract, schedule, evidence = prepare(run, True)
    compare("checkpoint restart method", read(run / "configs/soft-spec.json")["method"] == "ckpt_restart",
            os.environ.get("RESIHP_METHOD") == "ckpt_restart")
    compare("world size", config.world_size, int(world))
    compare("worker config", asdict(config), read(train))
    compare("physical trace", schedule, read(faults))
    identity = read(run / "launch.json")
    compare("workload", contract, identity["contract"])
    compare("evidence", evidence, identity["evidence_identity"])


if __name__ == "__main__":
    if sys.argv[1] == "--finish":
        run = external(sys.argv[2])
        code = int(sys.argv[3])
        write(run / "status.json", dict(status="failed" if code else "finished", exit_code=code))
    else:
        try:
            validate(*sys.argv[1:])
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            write(external(sys.argv[1]) / "status.json", dict(status="blocked", error=str(exc)))
            raise
