"""Observe the HCU-adapted uniform pretrain_gpt.py with the signed 14B sample export."""

from functools import wraps
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import os
from pathlib import Path
import runpy
import sys
import time

from .component_contract import contract, train_config
from .eval import check_allocator, compare, read
from .observe import Events, root
from .sample_cache import Samples, witness


IMAGE_MEGATRON = Path("/workspace/Megatron-LM")
LAYERS = {"native_tp4": [5] * 8, "native_tp1": [1] * 27 + [3] * 4 + [1]}
HOOKS = [
    "BlendedMegatronDatasetBuilder.build: read-only cache and replica-contiguous row IDs",
    "forward_step_func: witness consumed first-stage CPU rows, strip sample IDs",
    "train_step: effective layout, update status, optimizer LR and scheduler progress",
    "training_log: commit clock, consumed samples, next LR and allocator peaks",
    "rank 0: supervisor TCPStore ready and last-commit notifications",
]


def train_argv(world_size, stage):
    if world_size not in (64, 128) or stage not in LAYERS:
        raise ValueError("native references require 64 or 128 GPUs and native_tp4 or native_tp1")
    work = contract(world_size)
    pp = len(LAYERS[stage])
    tp = 32 // pp
    argv = """--use-mcore-models --transformer-impl local --no-persist-layer-norm --no-data-sharding
    --num-layers 40 --hidden-size 5120 --ffn-hidden-size 17408 --num-attention-heads 40
    --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope --rotary-base 1000000
    --swiglu --normalization RMSNorm --disable-bias-linear --qk-layernorm
    --untie-embeddings-and-output-weights --group-query-attention --num-query-groups 8 --kv-channels 128
    --attention-softmax-in-fp32 --no-masked-softmax-fusion --no-gradient-accumulation-fusion
    --bf16 --micro-batch-size 1 --context-parallel-size 1 --eval-iters 0 --eval-interval 100000
    --train-iters 20 --log-interval 1 --timing-log-level 0 --seed 1234 --use-tp-pp-dp-mapping
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --no-align-grad-reduce --optimizer adam --lr 1e-5 --min-lr 1e-6 --lr-decay-style cosine
    --lr-warmup-iters 0 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8
    --weight-decay 0.01 --clip-grad 1 --init-method-std 0.02 --attention-dropout 0.1
    --hidden-dropout 0.1 --tokenizer-type HuggingFaceTokenizer --split 98,1,1""".split()
    argv += ["--tensor-model-parallel-size", str(tp), "--pipeline-model-parallel-size", str(pp),
             "--global-batch-size", str(work["gbs"]), "--lr-decay-iters", str(work["lr_decay_iters"]),
             "--tokenizer-model", work["tokenizer"], "--data-path", work["data_path"],
             "--make-vocab-size-divisible-by", str(1024 // tp)]
    if pp == 32:
        argv += ["--pipeline-model-parallel-layout", "E" + "|".join("t" * n for n in LAYERS[stage]) + "L"]
    return argv


class _Rows:
    """The native MBS=1 sampler interleaves replicas. SOFT assigns each a consecutive slice."""

    def __init__(self, spec, mask):
        c = train_config("m1", spec["cache_dir"], spec["world_size"])
        self.arrays = Samples(c).arrays
        self.dp, self.gbs, self.size = c.dp, c.batch_size, c.iterations * c.batch_size
        self.create_mask, self.mask = mask, None

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        import torch

        step, offset = divmod(index, self.gbs)
        microbatch, replica = divmod(offset, self.dp)
        row = (step * self.gbs + replica * 128 + microbatch) % len(self.arrays["sample_ids"])
        item = {k: torch.from_numpy(self.arrays[k][row].copy())
                for k in ("tokens", "labels", "loss_mask", "position_ids")}
        item["sample_ids"] = int(self.arrays["sample_ids"][row])
        if self.create_mask:
            if self.mask is None:
                self.mask = torch.ones((1, 2048, 2048), dtype=torch.bool).triu_(1)
            item["attention_mask"] = self.mask
        return item


def _observed_batches(iterator, samples):
    # Megatron's RerunDataIterator has __next__ but no __iter__.
    while True:
        try:
            batch = next(iterator)
        except StopIteration:
            return
        if samples is not None:
            samples.append(witness(batch, 0))
        yield {k: v for k, v in batch.items() if k != "sample_ids"}


def _runtime(spec, log, model, args):
    import torch
    from megatron.core import mpu
    from megatron.core.utils import get_attr_wrapped_model

    layout = LAYERS[spec["stage"]]
    tp = 32 // len(layout)
    location = [mpu.get_data_parallel_rank(), mpu.get_pipeline_model_parallel_rank(),
                mpu.get_tensor_model_parallel_rank()]
    compare("native physical layout", [log.rank // 32, log.rank % 32 // tp, log.rank % tp], location)
    stage = location[1]
    decoder = get_attr_wrapped_model(model[0], "decoder")
    compare("native layer count", layout[stage], len(decoder.layers))
    if stage == 0:
        embedding = get_attr_wrapped_model(model[0], "embedding")
        compare("native embedding vocabulary", 152576, embedding.word_embeddings.weight.shape[0] * tp)
    if stage == len(layout) - 1:
        output = get_attr_wrapped_model(model[0], "output_layer")
        compare("native output vocabulary", 152576, output.weight.shape[0] * tp)
    expected = dict(train_iters=20, global_batch_size=spec["gbs"], micro_batch_size=1, seq_length=2048,
                    tensor_model_parallel_size=tp, pipeline_model_parallel_size=len(layout),
                    data_parallel_size=spec["world_size"] // 32, padded_vocab_size=152576, bf16=True,
                    use_distributed_optimizer=False, overlap_grad_reduce=False, timing_log_level=0,
                    recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1,
                    lr=1e-5, min_lr=1e-6, lr_decay_style="cosine", lr_warmup_iters=0,
                    lr_decay_iters=spec["contract"]["lr_decay_iters"], optimizer="adam", adam_beta1=0.9,
                    adam_beta2=0.999, adam_eps=1e-8, clip_grad=1., weight_decay=0.01, seed=1234,
                    save=None, load=None, dataloader_type="single")
    effective = {k: getattr(args, k) for k in expected}
    compare("native effective settings", expected, effective)
    if not args.do_train or getattr(args, "nonuniform_parallel_layout", None) is not None:
        raise ValueError("expected active uniform training")
    log.write("native_runtime", effective=effective, rank_location=location, torch=str(torch.__version__),
              hip=torch.version.hip, local_rank=args.local_rank)


def _install(spec, log, namespace):
    import torch
    from megatron.training import get_args, training
    from . import membership

    def build(builder):
        use_data = builder.is_built_on_rank()
        if not log.rank and not use_data:
            raise RuntimeError("rank 0 has no training dataset")
        rows = _Rows(spec, builder.config.create_attention_mask) if use_data else None
        return rows, None, None

    namespace["BlendedMegatronDatasetBuilder"].build = build
    # The HCU adaptor replaces train. Observe its actual globals after adaptor initialization.
    space = training.train.__globals__
    train_step, training_log = space["train_step"], space["training_log"]
    store = None
    if not log.rank:
        store = membership.connect(os.environ[membership.HOST_ENV], int(os.environ[membership.PORT_ENV]))
    gbs = spec["gbs"]
    state = dict(completed=0)

    @wraps(train_step)
    def step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, *rest, iteration):
        args = get_args()
        compare("native cursor", (state["completed"], iteration * gbs, iteration * gbs),
                (iteration, args.consumed_train_samples, opt_param_scheduler.num_steps))
        if iteration == 0:
            _runtime(spec, log, model, args)
            if store is not None:
                store.set("experiment/train_ready", "1")
            torch.cuda.reset_peak_memory_stats()
        samples = []

        @wraps(forward_step_func)
        def forward(iterator, model, *a, **kw):
            if iterator is not None:
                iterator = _observed_batches(iterator, samples if log.rank % 32 == 0 else None)
            return forward_step_func(iterator, model, *a, **kw)

        lr = float(optimizer.param_groups[0]["lr"])
        start = time.monotonic_ns()
        result = train_step(forward, data_iterator, model, optimizer, opt_param_scheduler, *rest,
                            iteration=iteration)
        if result[1] or result[2] or result[3] or opt_param_scheduler.num_steps != (iteration + 1) * gbs:
            raise RuntimeError("native optimizer skipped an update or requested checkpoint/exit")
        compare("native input witnesses", 128 if log.rank % 32 == 0 else 0, len(samples))
        loss = result[0].get("lm loss")
        state["pending"] = dict(start_ns=start, samples=samples, lr=lr,
                                learning_rate=float(optimizer.param_groups[0]["lr"]),
                                loss=float(loss.detach().item()) if loss is not None else None)
        return result

    @wraps(training_log)
    def commit(loss_dict, total_loss_dict, learning_rate, iteration, *a, **kw):
        result = training_log(loss_dict, total_loss_dict, learning_rate, iteration, *a, **kw)
        now, wall = time.monotonic_ns(), time.time_ns()
        pending = state.pop("pending")
        consumed = int(get_args().consumed_train_samples)
        compare("native successful commit", (state["completed"] + 1, iteration * gbs), (iteration, consumed))
        log.write("native_commit", iteration=iteration, end_ns=now, commit_wall_ns=wall,
                  interval_start_ns=state.get("previous", pending["start_ns"]), consumed_samples=consumed,
                  optimizer_step=iteration, active_gpus=spec["world_size"],
                  peak_bytes=torch.cuda.max_memory_allocated(), **pending)
        state.update(completed=iteration, previous=now)
        torch.cuda.reset_peak_memory_stats()
        if store is not None and iteration == 20:
            store.set("experiment/last_commit", "1")
        return result

    space.update(train_step=step, training_log=commit)
    return state


def _native_paths(vendor, paths):
    first = [str(vendor), str(vendor / "Megatron-LM")]
    legacy = IMAGE_MEGATRON.resolve()
    return first + [p for p in paths if p and p not in first and not Path(p).resolve().is_relative_to(legacy)]


def native_pythonpath(vendor):
    return os.pathsep.join(_native_paths(vendor, os.environ.get("PYTHONPATH", "").split(os.pathsep)))


def _isolate_native(vendor):
    os.environ["PYTHONPATH"] = native_pythonpath(vendor)
    sys.path[:] = _native_paths(vendor, sys.path)
    # Both top-level packages in the signed archive are PEP 420 namespaces.
    # Freeze their search locations so another installation cannot contribute children.
    packages = {"hcu_megatron": vendor / "hcu_megatron", "megatron": vendor / "Megatron-LM/megatron"}
    helpers = ("gpt_builders", "input_store", "model_provider", "pretrain_gpt")
    for name in tuple(sys.modules):
        if name.partition(".")[0] in packages or name in helpers:
            del sys.modules[name]
    for name, folder in packages.items():
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(folder)]
        sys.modules[name] = module_from_spec(spec)


def _bootstrap(vendor, script):
    _isolate_native(vendor)
    # Keep pretrain_gpt's import order: importing the HCU adaptor installs patches.
    namespace = runpy.run_path(script, run_name="native_bootstrap")
    for name in ("hcu_megatron.megatron_adaptor", "hcu_megatron.training.arguments",
                 "megatron.training", "megatron.core", "megatron.training.training",
                 "gpt_builders", "input_store", "model_provider"):
        source = getattr(import_module(name), "__file__", None)
        print(f"[native-import] {name} __file__={source}", flush=True)
        if not source or not Path(source).resolve(strict=True).is_relative_to(vendor):
            raise RuntimeError(f"{name} loaded outside the verified archive: {source}")
    return namespace


def main():
    log = Events(int(os.environ["RANK"]))
    state = {}
    try:
        spec = read(root() / "configs/soft-spec.json")
        check_allocator(os.environ)
        compare("native worker", (spec["world_size"], log.rank % 8, "torchrun", "1"),
                (int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"]),
                 os.environ["LAUNCH_BACKEND"], os.environ["TORCH_COMPILE_DISABLE"]))
        compare("native argv", train_argv(spec["world_size"], spec["stage"]), spec["argv"])
        vendor = root() / "native_src"
        compare("native source directory", vendor, Path(os.environ["CK14_NATIVE_DIR"]).resolve(strict=True))
        script = str(vendor / "pretrain_gpt.py")
        sys.argv = [script, *spec["argv"]]
        namespace = _bootstrap(vendor, script)
        state = _install(spec, log, namespace)
        runpy.run_path(script, run_name="__main__")
        compare("native completed optimizer updates", 20, state["completed"])
        log.write("finished", iteration=20)
    except BaseException as exc:
        log.write("error", status="failed", phase="native", iteration=state.get("completed", 0),
                  error=repr(exc))
        raise
    finally:
        log.fp.close()


if __name__ == "__main__":
    main()
