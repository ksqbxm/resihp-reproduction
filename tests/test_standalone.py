"""Exercise the four bundled runs without a reference checkout or scheduler."""

import json

import pytest

from resihp.eval import main, read, write
from resihp.eval_contract import local_manifest
from test_eval_atomic import shared_inputs


@pytest.mark.parametrize("world", [32, 64])
def test_standalone_dry_run(tmp_path, capsys, monkeypatch, world):
    cases = ["no_fault", "single_gpu"]
    monkeypatch.delenv("SOFT_REPO", raising=False)
    monkeypatch.setenv("RESIHP_GROUP_WARMUP", "0")
    monkeypatch.setattr("resihp.eval.published_weak_trace", lambda *_: pytest.fail("external trace"))
    spec = read(local_manifest(world)["runs"][0])
    cache, out = tmp_path / "cache", tmp_path / "output"
    shared_inputs(cache / f"{world}g" / "8b", spec)
    main(["generate", "--world-size", str(world), "--output-dir", str(out),
          "--shared-cache-root", str(cache)])
    capsys.readouterr()
    assert {p.name for p in out.iterdir() if p.is_dir()} == {f"resihp-8b-{case}-r0" for case in cases}
    for case in cases:
        run = out / f"resihp-8b-{case}-r0"
        command = ["run", "--run-dir", str(run), "--dry-run"]
        main(command)
        preview = json.loads(capsys.readouterr().out)
        assert "soft_repo" not in preview
        assert preview["environment"]["TORCH_COMPILE_DISABLE"] == "1"
        assert preview["environment"]["RESIHP_GROUP_WARMUP"] == "1"
        assert preview["checkpoint_interval"] == 20
        train = read(run / "configs/train.json")
        assert train["initial_layer_ranges"] == [[0, 10], [10, 20], [20, 30], [30, 36]]
        assert train["batch_size"] == world and train["lr_decay_iters"] == 18
        assert train["checkpoint_interval"] == 20
        assert train["iterations"] == (5 if case == "no_fault" else 7)
        if case == "no_fault":
            assert preview["faults"] == [] and preview["contract"]["steady_window"] == [[3, 4, 5]]
        launch = read(run / "launch.json")
        assert launch["optimizer_schedule"]["lr_decay_steps"] == 18 * world
        assert launch["optimizer_schedule"]["wd_incr_steps"] == train["iterations"] * world
        assert "runtime" not in launch["evidence_identity"]
        layout_file = run / "configs/layout.json"
        layout = read(layout_file)
        layout["replicas"][0]["stages"][0]["layers"][1] = 9
        write(layout_file, layout)
        with pytest.raises(ValueError, match="initial layout"):
            main(command)
