from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {"owner": "audiohub", "retries": 0}

# Хелпер, чтобы не дублировать PYTHONPATH
def py_module(module: str, run_id: str, extra: str = "") -> str:
    # Важно: export + python -m (тогда относительные импорты внутри пакета работают)
    cmd = (
        "export PYTHONPATH=/opt/airflow/workspace && "
        f"python -m {module} --run-id {run_id}"
    )
    if extra:
        cmd += f" {extra}"
    return cmd


with DAG(
    dag_id="audiohub_demo_run",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2024, 1, 1),
    schedule=None,  # запуск вручную
    catchup=False,
    tags=["audiohub", "demo"],
) as dag:
    # ВАЖНО: run_id используем как ts_nodash (одинаково во всех тасках)
    run_id = "{{ ts_nodash }}"

    wait_ready = BashOperator(
        task_id="wait_ready",
        bash_command=py_module("src.jobs.airflow.demo.wait_ready", run_id),
    )

    loki_marker = BashOperator(
        task_id="write_loki_marker",
        bash_command=py_module("src.jobs.airflow.demo.write_loki_marker", run_id),
    )

    bench_no_payload = BashOperator(
        task_id="bench_no_payload",
        bash_command=py_module(
            "src.jobs.airflow.demo.run_bench",
            run_id,
            extra="--payload false",
        ),
    )

    bench_payload = BashOperator(
        task_id="bench_payload",
        bash_command=py_module(
            "src.jobs.airflow.demo.run_bench",
            run_id,
            extra="--payload true",
        ),
    )

    prom_snapshot = BashOperator(
        task_id="collect_prom_snapshot",
        bash_command=py_module("src.jobs.airflow.demo.collect_prom_snapshot", run_id),
    )

    loki_snapshot = BashOperator(
        task_id="collect_loki_snapshot",
        bash_command=py_module("src.jobs.airflow.demo.collect_loki_snapshot", run_id),
    )

    log_mlflow = BashOperator(
        task_id="log_run_to_mlflow",
        bash_command=py_module("src.jobs.airflow.demo.log_run_to_mlflow", run_id),
    )

    report = BashOperator(
        task_id="build_report",
        bash_command=py_module("src.jobs.airflow.demo.build_report", run_id),
    )

    wait_ready >> loki_marker >> [bench_no_payload, bench_payload] >> prom_snapshot >> loki_snapshot >> log_mlflow >> report
