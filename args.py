import argparse
import os


def get_parser():
    parser = argparse.ArgumentParser(description='LAVT training and testing')
    parser.add_argument('--output-dir', default=os.environ.get("OUTPUT_DIR", "./checkpoints/"), help='path where to save checkpoint weights')
    parser.add_argument('--pin_mem', action='store_true',
                        help='If true, pin memory when using the data loader.')

    # Full model: --version default --fuse default, or don't specify any of these
    # PWAM-only: --version none --fuse default or don't specify --fuse
    # LP-only: --version default --fuse simple
    # super baseline: --version none --fuse simple

    # add
    parser.add_argument("--task_name", type=str,
                        default="SAM2-S-1024-IBLIP2-Vicun7B-Query-1-FT-QFormer-Fusion-In-Image-Pass-Next-Layer-CNN-Token-Fusion-AMP-E-40-All")
    parser.add_argument("--model_cfg", type=str, default="sam2_hiera_b+.yaml", help="model config file")
    parser.add_argument("--ablation", choices=["full", "baseline", "mma_only", "tmfm_only"],
                        default="full", help="Controlled SAM2 ablation; all modes keep the same Q-Former.")
    parser.add_argument("--tmfm_output", choices=["text", "query", "all", "cls"], default="text",
                        help="Output tokens of the second Q-Former pass when TMFM is enabled.")
    parser.add_argument("--val_dataset", choices=["refcoco", "refcoco+", "refcocog", "qata", "mosmed"], default=None,
                        help="Validation dataset; defaults to training dataset, or refcoco for mixed training.")
    parser.add_argument("--val_split_by", choices=["unc", "umd", "google"], default=None)
    parser.add_argument("--seed", type=int, default=14159265)
    parser.add_argument("--val_batch_size", type=int, default=4,
                        help="Maximum number of captions per object evaluated in one forward pass.")
    parser.add_argument("--val_amp", action="store_true",
                        help="Enable CUDA AMP during validation; may slightly change metrics.")
    parser.add_argument("--medical_test_only", action="store_true",
                        help="Skip training and test the validation-best medical checkpoint beside --resume.")
    parser.add_argument("--exclude_eval_images", action="store_true",
                        help="Remove training refs whose images occur in any loaded dataset's held-out refs.")
    parser.add_argument("--controlled_visuals", action="store_true",
                        help="Save every evaluated prediction and probability map without comparison-file dependencies.")
    parser.add_argument("--sam2_pretrain_path", type=str,
                        default=os.environ.get("SAM2_PRETRAIN_PATH", os.path.join(
                            os.environ.get("PRETRAIN_WEIGHT_ROOT", "/home/v-zuoleili/Pretrain"),
                            "sam2.1_hiera_small.pt")))
    parser.add_argument("--sam_model_type", type=str, default="vit_b", choices=["vit_b", "vit_h"],
                        help="Segment Anything image encoder/mask decoder variant for SAM_RIS.")
    parser.add_argument("--sam_pretrain_path", type=str, default=os.environ.get("SAM_PRETRAIN_PATH"),
                        help="Path to original SAM checkpoint. Uses PRETRAIN_WEIGHT_ROOT when set.")
    parser.add_argument("--blip2_path", type=str,
                        default=os.environ.get("BLIP2_PATH", os.path.join(
                            os.environ.get("PRETRAIN_WEIGHT_ROOT", "/data/weights/Pretrain"),
                            "instruct_blip_vicuna7b_trimmed.pth")))
    parser.add_argument("--blip2_vit_model", type=str, default="eva_clip_g", choices=["clip_L", "eva_clip_g"],
                        help="Vision transformer model for BLIP-2.")
    parser.add_argument("--work_dir", type=str, default=os.environ.get("WORK_DIR", "./work_dir"))
    parser.add_argument("--log_path", type=str, default=os.environ.get("LOG_PATH", "./log_path"))
    parser.add_argument("--pred_save_dir", type=str, default=os.environ.get("PRED_SAVE_DIR", "./pred_visual"))
    # train
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--bbox_shift", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay (default: 0.01)")
    parser.add_argument("--lr", type=float, default=1e-4, metavar="LR", help="learning rate (absolute lr), 1e-4, 6e-5")
    parser.add_argument("--mask_decoder_lr", type=float, default=3e-5, metavar="LR",
                        help="learning rate (absolute lr), 6e-5")
    parser.add_argument("--grad_accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0,
                        help="Clip gradient norm after AMP unscale. Set <= 0 to disable.")
    parser.add_argument("--logit_clip_value", type=float, default=32.0,
                        help="Clamp mask logits before loss. Set <= 0 to disable.")
    parser.add_argument("--disable_amp", action="store_true",
                        help="Disable mixed precision training when NaN/Inf is frequent.")
    # "/data/weights/MM_SAM/work_dir/full_mm_sam/ris_sam_model_e_40.pth"
    # /data/weights/MM_SAM/work_dir/mm_sam_tmfm_single_token/ris_sam_model_best.pth
    parser.add_argument("--resume", type=str, default=os.environ.get("RESUME_PATH"), help="Resuming training from checkpoint")
    parser.add_argument("--pretrain", type=str, default=os.environ.get("PRETRAIN_PATH"), help="Resuming training from checkpoint")

    parser.add_argument("--device", type=str, default="0")
    parser.add_argument('--image_size', type=int, default=1024, help='image_size')
    parser.add_argument("--cnn_img_size", type=int, default=480, help='cnn_img_size')
    parser.add_argument('--ytvos_path', type=str, default=os.environ.get("YTVOS_PATH", "/data/lizuolei/data/ref-youtube-vos/"))
    parser.add_argument('--coco_path', type=str, default=os.environ.get("COCO_PATH", "/home/v-zuoleili/Data/coco/"))
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")
    parser.add_argument('--num_frames', default=3, type=int,
                        help="Number of clip frames for training")
    parser.add_argument('--max_skip', default=3, type=int, help="max skip frame number")

    parser.add_argument('--dataset_file', default='refcoco', help='Dataset name')

    parser.add_argument("--print_interval", type=int, default=20)
    parser.add_argument("--train_visual", action='store_true')
    parser.add_argument("--save_visual_interval", type=int, default=1000)
    parser.add_argument("--visualize_encoder_focus", action="store_true",
                        help="Save stage-wise visual encoder activation maps before/after text-query fusion during testing.")
    parser.add_argument("--encoder_focus_samples", type=int, default=8,
                        help="Maximum number of caption instances to save for visual encoder focus visualization.")
    parser.add_argument("--encoder_focus_dir", type=str, default=os.environ.get("ENCODER_FOCUS_DIR"),
                        help="Directory for visual encoder focus outputs. Defaults to pred_save_dir/encoder_focus.")
    parser.add_argument("--encoder_focus_keep_percent", type=float, default=15.0,
                        help="Keep only the top percentage of activation responses in encoder focus heatmaps.")
    parser.add_argument("--encoder_focus_heatmap_postprocess", type=str, default="softmax_max_cc",
                        choices=["none", "softmax", "max_cc", "softmax_max_cc"],
                        help="Post-process encoder focus heatmaps before overlay.")
    parser.add_argument("--encoder_focus_softmax_temp", type=float, default=0.03,
                        help="Temperature for heatmap softmax post-processing; smaller values produce sharper maps.")
    parser.add_argument("--encoder_focus_attn_reduce", type=str, default="max",
                        choices=["max", "mean", "sum", "topk_mean", "query"],
                        help="How to reduce image-to-query attention weights over multimodal query tokens.")
    parser.add_argument("--encoder_focus_query_idx", type=int, default=0,
                        help="Query token index used when --encoder_focus_attn_reduce=query.")
    parser.add_argument("--encoder_focus_topk", type=int, default=3,
                        help="Number of strongest query tokens used when --encoder_focus_attn_reduce=topk_mean.")
    parser.add_argument("--visualize_gate_stats", action="store_true",
                        help="Collect and visualize gating weights in VisionMultiModalQueryFusionModule during testing.")
    parser.add_argument("--gate_stats_dir", type=str, default=os.environ.get("GATE_STATS_DIR"),
                        help="Directory for gate statistics outputs. Defaults to pred_save_dir/gate_stats.")
    parser.add_argument("--gate_stats_interval", type=int, default=5,
                        help="Collect gate statistics every N caption instances during testing.")
    parser.add_argument("--gate_stats_samples", type=int, default=100,
                        help="Maximum number of caption instances used for gate statistics.")
    parser.add_argument("--gate_visual_samples", type=int, default=8,
                        help="Maximum number of caption instances used for gate heatmap visualization. Set <= 0 to save all sampled instances.")
    parser.add_argument("--distributed", action='store_true')
    
    parser.add_argument('--refer_data_root', default=os.environ.get("REFER_DATA_ROOT", "/home/v-zuoleili/Data/coco"), help='REFER dataset root directory')
    parser.add_argument("--medical_data_root", default=os.environ.get("MEDICAL_DATA_ROOT", "/data2/lizuolei/data"),
                        help="Parent of QaTa-COV19/ and MosMedDataPlus/.")
    parser.add_argument("--mosmed_prompt", choices=["original", "generic"], default="original",
                        help="MosMedData+ only: use original descriptions or a fixed CT infection-segmentation prompt.")
    parser.add_argument("--medical_split_setting", choices=["standard", "trainval_test"], default="standard",
                        help="Medical data only: standard splits, or train+val training with test used for "
                             "model-selection validation (no independent test set).")
    parser.add_argument('--dataset', default='all', help='refcoco, refcoco+, refcocog, a2d, ytvos, joint'
                                                             'refs+ytvos; qata, mosmed for medical referring segmentation')

    parser.add_argument('--split', default='train', help='only used when testing')
    parser.add_argument('--splitBy', default='unc', help='change to umd or google when the dataset is G-Ref (RefCOCOg)')

    parser.add_argument("--query_num", type=int, default=32, help="the number of query num from blip2")
    parser.add_argument("--val_interval", type=int, default=1,
                        help="Run refcoco val evaluation every N epochs. Set <= 0 to disable validation.")
    parser.add_argument("--val_print_interval", type=int, default=100,
                        help="Print validation metrics every N validation loader steps.")
    parser.add_argument("--auto_resume", action="store_true",
                        help="Automatically resume from the newest checkpoint under work_dir/task_name-*.")
    
    return parser


if __name__ == "__main__":
    parser = get_parser()
    args_dict = parser.parse_args()
