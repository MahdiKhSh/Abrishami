"""Structured experiment logger: training.log, JSONL, CSV, TensorBoard, and ETA tracking."""

from __future__ import annotations

import csv
import datetime
import json
import logging
import os
import sys
import time
from typing import Any, Dict, Optional


class StructuredExperimentLogger:
    """
    Unified logging sink producing:
      - <save_path>/training.log (human-readable)
      - <save_path>/metrics_iter.jsonl (iteration telemetry)
      - <save_path>/metrics_epoch.jsonl (epoch & class-wise evaluation telemetry)
      - <save_path>/metrics_epoch.csv (spreadsheet-ready epoch summary)
      - <save_path>/summary.json (latest live status for SSH reconnect monitoring)
      - TensorBoard events (optional)
    """

    def __init__(
        self,
        save_path: str,
        experiment_id: str,
        use_tensorboard: bool = True,
        rank: int = 0,
    ) -> None:
        self.save_path = os.path.abspath(save_path)
        self.experiment_id = experiment_id
        self.rank = rank
        self.start_wall_time = time.time()
        self.writer = None

        if self.rank == 0:
            os.makedirs(self.save_path, exist_ok=True)

        self.logger = self._build_python_logger()

        if self.rank == 0 and use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=os.path.join(self.save_path, "tb"))
            except Exception as exc:
                self.logger.warning("TensorBoard SummaryWriter unavailable: %s", exc)

        self.iter_jsonl_path = os.path.join(self.save_path, "metrics_iter.jsonl")
        self.epoch_jsonl_path = os.path.join(self.save_path, "metrics_epoch.jsonl")
        self.epoch_csv_path = os.path.join(self.save_path, "metrics_epoch.csv")
        self.summary_json_path = os.path.join(self.save_path, "summary.json")

    def _build_python_logger(self) -> logging.Logger:
        logger_name = f"evigeo.{self.experiment_id}"
        py_logger = logging.getLogger(logger_name)
        py_logger.setLevel(logging.INFO)
        py_logger.propagate = False

        # Clear stale handlers cleanly (fixes AUDIT-LOW-02 idempotency bug)
        if py_logger.handlers:
            for h in list(py_logger.handlers):
                py_logger.removeHandler(h)

        if self.rank == 0:
            fmt = logging.Formatter("[%(asctime)s][%(levelname)7s] %(message)s", "%Y-%m-%d %H:%M:%S")
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            py_logger.addHandler(sh)

            fh = logging.FileHandler(os.path.join(self.save_path, "training.log"), mode="a", encoding="utf-8")
            fh.setFormatter(fmt)
            py_logger.addHandler(fh)
        else:
            py_logger.addHandler(logging.NullHandler())

        return py_logger

    def info(self, msg: str, *args: Any) -> None:
        if self.rank == 0:
            self.logger.info(msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        if self.rank == 0:
            self.logger.warning(msg, *args)

    def error(self, msg: str, *args: Any) -> None:
        if self.rank == 0:
            self.logger.error(msg, *args)

    def _append_jsonl(self, path: str, record: Dict[str, Any]) -> None:
        if self.rank != 0:
            return
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_iteration(self, record: Dict[str, Any], log_to_console: bool = False) -> None:
        if self.rank != 0:
            return
        payload = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "experiment_id": self.experiment_id,
            **record,
        }
        self._append_jsonl(self.iter_jsonl_path, payload)

        step = int(record.get("global_opt_step", 0))
        if self.writer is not None:
            for key in (
                "loss_total",
                "loss_sup",
                "loss_unsup",
                "loss_evi",
                "loss_iou",
                "loss_proto",
                "loss_feat",
                "lr_backbone",
                "grad_norm",
                "grad_norm_pre",
                "grad_norm_post",
                "grad_norm_backbone",
                "grad_norm_decoder",
                "grad_norm_classifier",
                "grad_norm_aux",
                "clip_coef",
                "ema_ratio",
                "mask_accept_ratio",
                "recovered_pixel_ratio",
                "proto_agree_ratio",
                "sgmix_paste_ratio",
                "feat_cos_sim",
                "mean_vacuity",
                "mean_entropy",
                "mean_dual_jsd",
                "head_grad_cos",
                "peak_vram_gb",
            ):
                if key in record and record[key] is not None:
                    self.writer.add_scalar(f"train/{key}", float(record[key]), step)

        if log_to_console:
            eta_str = str(datetime.timedelta(seconds=int(record.get("eta_sec", 0))))
            cos_val = record.get("head_grad_cos")
            cos_str = f", GradCos: {cos_val:+.3f}" if cos_val is not None else ""
            vac_val = record.get("mean_vacuity")
            vac_str = f", Vac: {vac_val:.3f}" if vac_val is not None else ""
            rec_val = record.get("recovered_pixel_ratio")
            rec_str = f", Rec: {rec_val:.3f}" if rec_val is not None else ""
            sgm_val = record.get("sgmix_paste_ratio")
            sgm_str = f", SGMix: {sgm_val:.3f}" if sgm_val is not None else ""
            gn_pre = record.get("grad_norm_pre", record.get("grad_norm"))
            gn_post = record.get("grad_norm_post")
            if gn_pre is not None and gn_post is not None and abs(float(gn_pre) - float(gn_post)) > 1e-3:
                gn_str = f", Grad: {gn_pre:.2f}->{gn_post:.2f}"
            elif gn_pre is not None:
                gn_str = f", Grad: {gn_pre:.2f}"
            else:
                gn_str = ""
            self.info(
                "Ep [%03d/%03d] Step [%04d/%04d] | LR: %.2e | Loss: %.4f (x: %.4f, u: %.4f) "
                "| Accept: %.3f%s%s%s%s%s | VRAM: %.2fGB | %.2fs/it | ETA: %s",
                record["epoch"],
                record["total_epochs"] - 1,
                record["opt_step_in_epoch"],
                record["steps_per_epoch"],
                record["lr_backbone"],
                record["loss_total"],
                record["loss_sup"],
                record["loss_unsup"],
                record["mask_accept_ratio"],
                rec_str,
                sgm_str,
                vac_str,
                cos_str,
                gn_str,
                record.get("peak_vram_gb", 0.0),
                record.get("step_time_sec", 0.0),
                eta_str,
            )

    def log_epoch(self, record: Dict[str, Any]) -> None:
        if self.rank != 0:
            return
        payload = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "experiment_id": self.experiment_id,
            **record,
        }
        self._append_jsonl(self.epoch_jsonl_path, payload)

        # Write compact scalar row to CSV
        csv_fields = [
            "epoch",
            "global_opt_step",
            "loss_total",
            "loss_sup",
            "loss_unsup",
            "loss_evi",
            "grad_norm_pre_median",
            "grad_norm_pre_max",
            "grad_norm_post_median",
            "grad_norm_post_max",
            "spike_steps_count",
            "mask_accept_ratio",
            "student_miou",
            "ema_miou",
            "best_student_miou",
            "best_ema_miou",
            "ema_boundary_iou",
            "ema_small_obj_miou",
            "ema_ece",
            "epoch_time_sec",
            "val_time_sec",
            "peak_vram_gb",
            "cumulative_gpu_hours",
        ]
        write_header = not os.path.isfile(self.epoch_csv_path)
        active_fields = csv_fields
        if not write_header:
            try:
                with open(self.epoch_csv_path, "r", encoding="utf-8") as rf:
                    first_line = rf.readline().strip()
                if first_line:
                    active_fields = [c.strip() for c in first_line.split(",")]
            except OSError:
                active_fields = csv_fields
        with open(self.epoch_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=active_fields, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow({k: record.get(k, "") for k in active_fields})

        if self.writer is not None:
            ep = int(record["epoch"])
            for k in (
                "student_miou",
                "ema_miou",
                "best_ema_miou",
                "ema_boundary_iou",
                "ema_small_obj_miou",
                "ema_ece",
            ):
                if record.get(k) is not None:
                    self.writer.add_scalar(f"eval/{k}", float(record[k]), ep)
            per_cls_ema = record.get("ema_class_iou", {})
            for cls_name, iou_val in per_cls_ema.items():
                self.writer.add_scalar(f"eval_class_ema/{cls_name}", float(iou_val), ep)
            self.writer.flush()

        # Update live summary.json atomically for SSH reconnect dashboard
        summary_tmp = f"{self.summary_json_path}.tmp"
        with open(summary_tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(summary_tmp, self.summary_json_path)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
