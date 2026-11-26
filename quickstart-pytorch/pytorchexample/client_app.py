"""pytorchexample: A Flower / PyTorch app."""

import os
import time
import psutil
import tracemalloc
import pyRAPL
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

# Flower ClientApp
app = ClientApp()

try:
    pyRAPL.setup()
    rapl_available = True
except:
    rapl_available = False


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    process = psutil.Process(os.getpid())

    tracemalloc.start()

    if rapl_available:
        meter = pyRAPL.Measurement("fl_client_train")
        meter.begin()

    start_ctx = process.num_ctx_switches()
    start_cpu_time = process.cpu_times()
    start_wall_time = time.perf_counter()

    # Call the training function
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    end_wall_time = time.perf_counter()
    end_cpu_time = process.cpu_times()
    end_ctx = process.num_ctx_switches()

    _, peak_python_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_ram_usage_mb = process.memory_info().rss / (1024 * 1024)

    energy_joules = 0.0
    if rapl_available:
        meter.end()
        if meter.result and meter.result.pkg:
            energy_joules = sum(meter.result.pkg) / 1000000.0

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())

    metrics = {
        "train_loss": float(train_loss),
        "num-examples": len(trainloader.dataset),
        "wall_time_sec": float(end_wall_time - start_wall_time),
        "cpu_user_time_sec": float(end_cpu_time.user - start_cpu_time.user),
        "cpu_system_time_sec": float(end_cpu_time.system - start_cpu_time.system),
        "voluntary_ctx_switches": int(end_ctx.voluntary - start_ctx.voluntary),
        "involuntary_ctx_switches": int(end_ctx.involuntary - start_ctx.involuntary),
        "peak_traced_mem_mb": float(peak_python_mem_bytes / (1024 * 1024)),
        "rss_ram_usage_mb": float(rss_ram_usage_mb),
        "energy_joules": float(energy_joules),
        # "payload_bytes": int(payload_bytes),
    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
