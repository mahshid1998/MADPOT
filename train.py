import os
import argparse
import random
import numpy as np
import torch
import torchmetrics
from torch.nn import functional as F
from tqdm import tqdm
from Prompt.Prompt_chooser import PromptChooser
from CLIP.clip import create_model
from utils import augment_multimodal
from CLIP.adapter_OT import CLIP_Inplanted
import wandb

os.environ["TOKENIZERS_PARALLELISM"] = "false"
KEY_FILE = "key.json" # wandb key for login
from monai.losses import GeneralizedDiceFocalLoss

import warnings
import json
warnings.filterwarnings("ignore")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CLASS_INDEX = {'Brain': 2, 'Liver': 1, 'Retina_RESC': 0, 'Histopathology': -1, 'Chest': -2, 'Retina_OCT2017':-3}
invert_label_to_class = {4: 'Brain', 3: 'Liver', 2: 'retinal', 1: 'histopathological image', 0:'Chest X-ray film'}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description='Testing')
    parser.add_argument('--exp_name', type=str, help="name it")
    parser.add_argument('--model_name', type=str, default='ViT-L-14-336', help="ViT-B-16-plus-240, ViT-L-14-336")
    parser.add_argument('--pretrain', type=str, default='openai', help="laion400m, openai")
    parser.add_argument('--obj', type=str, default='Liver', help='target dataset for few shot (it should be in CLASS_INDEX), dataset out for zero shot')
    parser.add_argument('--data_path', type=str, default='./data/')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--save_model',  action="store_true")
    parser.add_argument('--save_path', type=str, default='./ckpt/')
    parser.add_argument('--img_size', type=int, default=240)
    parser.add_argument("--epoch", type=int, default=60, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--features_list", type=int, nargs="+", default=[12, 24], help="List of layers for applying adapter and projection(24)")
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--shot', type=int, default=16, help="Number of training samples per class (few-shot setting)")
    parser.add_argument('--iterate', type=int, default=0, help="few shot samples indices for reproducibility")
    parser.add_argument('--visionA', type=str, default="MFCFC", help="Adapter architecture type")

    parser.add_argument('--text_mood', type=str, default='learnable', help="Prompt learning strategy. Choices: 'fix', 'learnable'")
    parser.add_argument('--prompt_strategy', type=str, default="tradeoff", help="The prompt strategy for training: (Partial)optimal transport (i.e. ot), tradeoff (cl + ot), normal (cl), fix")
    parser.add_argument('--N', type=int, default=4, help="number of learnable prompts per class")
    parser.add_argument('--n_ctx', type=int, default=4, help="len of learnable tokens")
    parser.add_argument('--partial', type=float, default=0.8, help="the transport ratio")
    parser.add_argument('--setup', type=str, default="few", help="zero-shot or few-shot scenario")

    args = parser.parse_args()
    setup_seed(args.seed)

    ##############################################
    # start a new wandb run to track this script #
    ##############################################
    # Read wandb API key from key.json
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r") as f:
                key_data = json.load(f)
                wandb.login(key=key_data["api_key"])
                print("Successfully logged in to wandb using key.json")
        except Exception as e:
            print(f"Failed to read wandb API key from {KEY_FILE}: {e}")
    else:
        print(f"No {KEY_FILE} found. Create a file with format: {{\"api_key\": \"YOUR-WANDB-API-KEY\"}}")

    wandb.init(
        # set the wandb project where this run will be logged
        project="MADPOT",
        name=args.exp_name,
        config=args
    )

    #############################################
    # Instantiating CLIP model and add adapters #
    #############################################
    # fixed feature extractor, CLIP frozen
    clip_model = create_model(model_name=args.model_name, img_size=args.img_size, device=device,
                              pretrained=args.pretrain, require_pretrained=True)

    clip_model.to(device)
    clip_model.eval()

    # add adapter and projection on CLIP
    model = CLIP_Inplanted(args, clip_model=clip_model).to(device)
    model.eval()

    # set only the adapters learnable
    for name, param in model.named_parameters():
        if "det_adapters" in name:
            param.requires_grad = True  # Keep these trainable
        else:
            param.requires_grad = False  # Freeze everything else

    ###############################
    # load test and train dataset #
    ###############################
    kwargs = {'num_workers': 4, 'pin_memory': True} if torch.cuda.is_available() else {}
    if args.setup == "zero":
        from dataset.data_loader_zero_shot import MedDataset_zero
        print("zero shot")
        test_dataset = MedDataset_zero(args.data_path, args.obj, args.img_size, args.shot, args.iterate)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size * 8, shuffle=False, **kwargs)
        augment_abnorm_img, augment_abnorm_mask, modal_abnormal = test_dataset.fewshot_abnorm_img, test_dataset.fewshot_abnorm_mask, test_dataset.fewshot_abnorm_modal
        augment_normal_img, modal_normal = test_dataset.fewshot_norm_img, test_dataset.fewshot_norm_modal
        B, _, H, W = augment_normal_img.shape
        augment_normal_mask = torch.zeros([B, 1, H, W])
        augment_fewshot_img = torch.cat([augment_abnorm_img, augment_normal_img], dim=0)
        augment_fewshot_mask = torch.cat([augment_abnorm_mask, augment_normal_mask], dim=0)
        augment_fewshot_label = torch.cat(
            [torch.Tensor([1] * len(augment_abnorm_img)), torch.Tensor([0] * len(augment_normal_img))], dim=0)

        # Convert the class names (strings) to integer labels using class_to_label mapping
        modal_abnormal_intlabel = [CLASS_INDEX[name] for name in modal_abnormal]
        modal_normal_intlabel = [CLASS_INDEX[name] for name in modal_normal]

        # Convert the lists of integer labels to PyTorch tensors
        tensor_abnorm_modal = torch.tensor(modal_abnormal_intlabel)
        tensor_norm_modal = torch.tensor(modal_normal_intlabel)

        # Concatenate the tensors along dim=0 (along the first axis)
        few_shot_modal = torch.cat([tensor_abnorm_modal, tensor_norm_modal], dim=0)
        train_dataset = torch.utils.data.TensorDataset(augment_fewshot_img, augment_fewshot_mask, augment_fewshot_label,
                                                       few_shot_modal)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)
    elif args.setup == "few":
        print("few_shot loader")
        from dataset.data_loader_few_shot import MedDataset as MedDatasetfew_shot
        test_dataset = MedDatasetfew_shot(dataset_path=args.data_path,class_name=args.obj,resize=args.img_size,shot=args.shot, iterate=args.iterate)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size * 8, shuffle=False, **kwargs)

        if CLASS_INDEX[args.obj] < 0:
            augment_abnorm_img, augment_abnorm_mask, modal_abnormal = augment_multimodal(
                test_dataset.fewshot_abnorm_img,
                test_dataset.fewshot_abnorm_modal)
        else:
            augment_abnorm_img, augment_abnorm_mask, modal_abnormal = augment_multimodal(
                test_dataset.fewshot_abnorm_img,
                test_dataset.fewshot_abnorm_modal,
                test_dataset.fewshot_abnorm_mask)
        augment_normal_img, augment_normal_mask, modal_normal = augment_multimodal(test_dataset.fewshot_norm_img,
                                                                                   test_dataset.fewshot_norm_modal)

        augment_fewshot_img = torch.cat([augment_abnorm_img, augment_normal_img], dim=0)
        augment_fewshot_mask = torch.cat([augment_abnorm_mask, augment_normal_mask], dim=0)
        augment_fewshot_label = torch.cat(
            [torch.Tensor([1] * len(augment_abnorm_img)), torch.Tensor([0] * len(augment_normal_img))], dim=0)

        # Convert the class names (strings) to integer labels using class_to_label mapping
        modal_abnormal_intlabel = [CLASS_INDEX[name] for name in modal_abnormal]
        modal_normal_intlabel = [CLASS_INDEX[name] for name in modal_normal]

        # Convert the lists of integer labels to PyTorch tensors
        tensor_abnorm_modal = torch.tensor(modal_abnormal_intlabel)
        tensor_norm_modal = torch.tensor(modal_normal_intlabel)

        # Concatenate the tensors along dim=0 (along the first axis)
        few_shot_modal = torch.cat([tensor_abnorm_modal, tensor_norm_modal], dim=0)

        train_dataset = torch.utils.data.TensorDataset(augment_fewshot_img, augment_fewshot_mask, augment_fewshot_label,
                                                       few_shot_modal)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)
    else:
        raise RuntimeError("XoX, no such a scenario")

    #################
    # define losses #
    #################
    generalized = GeneralizedDiceFocalLoss(to_onehot_y=True) # for highly unbalanced segmentations
    loss_bce = torch.nn.BCEWithLogitsLoss()

    #####################
    # Learnable Prompts #
    #####################
    # text maker
    text_chooser = PromptChooser(clip_model, args, device)
    text_chooser.eval()
    for name, param in text_chooser.named_parameters():
        # param.requires_grad = True  # Keep these trainable
        if "prompt_learner" in name:
            param.requires_grad = True  # Keep these trainable
        else:
            param.requires_grad = False  # Freeze everything else
    # double check for learnable
    if args.prompt_strategy !="fix":
        text_chooser.prompt_maker_OT_normal.prompt_learner.requires_grad = True
        text_chooser.prompt_maker_OT_abnormal.prompt_learner.requires_grad = True

    best_result = 0

    #########################
    # Optimizers definition #
    #########################
    if args.prompt_strategy != "fix":
        optimizer_all = torch.optim.Adam(
            [{'params': text_chooser.prompt_maker_OT_normal.prompt_learner.parameters(), 'lr': args.learning_rate},
            {'params': text_chooser.prompt_maker_OT_abnormal.prompt_learner.parameters(), 'lr': args.learning_rate},
             {'params': model.det_adapters.parameters(), 'lr': args.learning_rate},
             ], betas=(0.5, 0.999))
    else:
        optimizer_all = torch.optim.Adam(
            [
             {'params': model.det_adapters.parameters(), 'lr': args.learning_rate},
             ], betas=(0.5, 0.999))

    counter = 0
    eval_flag = True
    for epoch in range(args.epoch):
        torch.cuda.empty_cache()
        print('epoch ', epoch+1, ':')
        loss_list = []
        eval_flag = True
        for (image, gt, label, cur_modal) in tqdm(train_loader):
            torch.cuda.empty_cache()
            counter += 1
            image = image.to(device)
            valid_indices = cur_modal >= 0  #  >= shows dataset has also segmentation mask available
            with (torch.cuda.amp.autocast()):
                text_OT, text_normal = text_chooser()
                scores_normal, scores_OT, seg_normal, seg_ot = model(image, text_OT, text_normal)
                # det loss
                det_loss = 0
                # det_loss_list = []
                image_label = label.to(device)
                for layer in range(len(args.features_list)):
                    if args.prompt_strategy == "ot":
                       scores_cur_OT = torch.softmax(scores_OT[layer], dim=-1)  # [batch, 2]
                       det_loss += loss_bce(scores_cur_OT[:, 1], image_label)
                    elif args.prompt_strategy == "normal" or args.prompt_strategy == "fix":
                        scores_cur_normal = torch.softmax(scores_normal[layer], dim=-1)  # [batch, 2]
                        det_loss += loss_bce(scores_cur_normal.mean(dim=1)[:, 1], image_label)
                    elif args.prompt_strategy == "tradeoff":
                        scores_cur_OT = torch.softmax(scores_OT[layer], dim=-1)  # [batch, 2]
                        scores_cur_normal = torch.softmax(scores_normal[layer], dim=-1)  # [batch, 2]
                        loss_curr = loss_bce(scores_cur_normal.mean(dim=1)[:, 1] + scores_cur_OT[:, 1], image_label)
                        det_loss += loss_curr
                    else:
                        raise RuntimeError("no such strategy for prompt")
                if valid_indices.any():
                    # pixel level
                    seg_loss = 0
                    mask = gt[valid_indices].to(device)  # [batch_size, 1, 240, 240]
                    mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
                    for layer in range(len(args.features_list)):
                        if args.prompt_strategy == "ot":
                            seg_scores_cur_ot = seg_ot[layer][valid_indices]  # [batch size, 289,2]
                            logit_seg = seg_scores_cur_ot
                        elif args.prompt_strategy == "normal" or args.prompt_strategy == "fix":
                            seg_scores_cur_normal = seg_normal[layer][valid_indices]  # [batch size,289,  2]
                            logit_seg = seg_scores_cur_normal
                        elif args.prompt_strategy == "tradeoff":
                            seg_scores_cur_ot = seg_ot[layer][valid_indices]  # [batch size, 289,2]
                            seg_scores_cur_normal = seg_normal[layer][valid_indices]  # [batch size,289,  2]
                            logit_seg =   seg_scores_cur_normal  + seg_scores_cur_ot
                        else:
                            raise RuntimeError("no such strategy for prompt")
                        B, L, C = logit_seg.shape  # B:4 C: 2, L: 293
                        H = int(np.sqrt(L))
                        logits_seg_interp = F.interpolate(logit_seg.permute(0, 2, 1).view(B, C, H, H),
                                                          size=args.img_size, mode='bicubic', align_corners=True)

                        logits_seg_interp = torch.softmax(logits_seg_interp, dim=1)
                        seg_loss += generalized(logits_seg_interp, mask)
                    loss = seg_loss + det_loss
                    optimizer_all.zero_grad()
                    loss.backward()
                    optimizer_all.step()
                else:
                    loss = det_loss
                    optimizer_all.zero_grad()
                    loss.backward()
                    optimizer_all.step()
                loss_list.append(loss.item())
            if eval_flag and epoch > -1:
                if args.setup =="few":
                    eval_flag = False
                result, auc, pauc, sim_text, modality_results = test(args, model, test_loader, text_chooser)
                # Log test results
                wandb.log({
                    'epoch': epoch + 1,
                    'counter': counter,
                    "sim_texts": sim_text.item(),
                    "AUC+pAUC": result,
                    "AUC": auc,
                    "pAUC": pauc,
                    'loss': np.mean(loss_list),
                })
                # Log per-modality results
                for modality, metrics in modality_results.items():
                    wandb.log({
                        'epoch': epoch + 1,
                        'counter': counter,
                        f'{modality}_AUC': metrics['AUC'],
                        f'{modality}_pAUC': metrics['pAUC']
                    })
                if result > best_result:
                    best_result = result
                    print("Best result\n")
                    wandb.log({
                        'epoch': epoch + 1,
                        'counter': counter,
                        "AUC+pAUCbest": result,
                        "AUCbest": auc,
                        "pAUCbest": pauc,
                    })
                    if args.save_model == 1:
                        ckp_path = os.path.join(args.save_path, f'{args.obj}.pth')
                        save_dict = {'det_adapters': model.det_adapters.state_dict(),}
                        # Update save_dict with text-related components
                        save_dict = text_chooser.save_prompt(save_dict)
                        # Save the checkpoint
                        torch.save(save_dict, ckp_path)
        print("Loss: ", np.mean(loss_list))


def test(args, model, test_loader, text_chooser):
    # Initialize dictionaries for each modality
    modality_metrics = {
        'Brain': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []},
        'Liver': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []},
        'Retina_RESC': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []},
        'Chest': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []},
        'Retina_OCT2017': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []},
        'Histopathology': {'gt_list': [], 'gt_mask_list': [], 'det_final': [], 'seg_final': []}
    }

    with torch.no_grad():
        text_OT, text_normal = text_chooser()
        sim_text = F.cosine_similarity(text_normal[0, :].T, text_normal[1, :].T, dim=0)

    for (image, y, mask, cur_modal) in tqdm(test_loader):
        image = image.to(device)
        y = y.to(device)
        mask = mask.to(device)
        mask[mask > 0.5], mask[mask <= 0.5] = 1, 0

        cur_modal_int = torch.tensor([CLASS_INDEX[name] for name in cur_modal], device=device)
        valid_indices = cur_modal_int >= 0

        with torch.no_grad(), torch.cuda.amp.autocast():
            scores_normal, scores_OT, seg_normal, seg_ot = model(image, text_OT, text_normal)

            # Detection head
            anomaly_scores_all = torch.zeros(image.size(0), device=device)
            for layer in range(len(args.features_list)):
                if args.prompt_strategy == "ot":
                    scores_cur_OT = torch.softmax(scores_OT[layer], dim=-1)
                    anomaly_scores_all += scores_cur_OT[:, 1]
                elif args.prompt_strategy == "normal" or args.prompt_strategy == "fix":
                    scores_cur_normal = torch.softmax(scores_normal[layer], dim=-1)
                    anomaly_scores_all += scores_cur_normal.mean(dim=1)[:, 1]
                elif args.prompt_strategy == "tradeoff":
                    scores_cur_OT = torch.softmax(scores_OT[layer], dim=-1)
                    scores_cur_normal = torch.softmax(scores_normal[layer], dim=-1)
                    anomaly_scores_all += scores_cur_normal.mean(dim=1)[:, 1] + scores_cur_OT[:, 1]

            # Store results by modality
            for idx, modality in enumerate(cur_modal):
                modality_metrics[modality]['det_final'].append(anomaly_scores_all[idx:idx + 1])
                modality_metrics[modality]['gt_list'].append(y[idx:idx + 1])

                if valid_indices[idx]:  # Keep original segmentation condition
                    score_maps = []
                    for layer in range(len(args.features_list)):
                        if args.prompt_strategy == "ot":
                            seg_scores_cur_ot = seg_ot[layer][idx:idx + 1]
                            logit_seg = seg_scores_cur_ot
                        elif args.prompt_strategy == "normal" or args.prompt_strategy == "fix":
                            seg_scores_cur_normal = seg_normal[layer][idx:idx + 1]
                            logit_seg = seg_scores_cur_normal
                        elif args.prompt_strategy == "tradeoff":
                            seg_scores_cur_ot = seg_ot[layer][idx:idx + 1]
                            seg_scores_cur_normal = seg_normal[layer][idx:idx + 1]
                            logit_seg =  seg_scores_cur_normal  + seg_scores_cur_ot

                        B, L, C = logit_seg.shape
                        H = int(np.sqrt(L))
                        logits_seg_interp = F.interpolate(logit_seg.permute(0, 2, 1).view(B, C, H, H),
                                                          size=args.img_size, mode='bicubic', align_corners=True)

                        logits_seg_interp = torch.softmax(logits_seg_interp, dim=1)
                        score_maps.append(logits_seg_interp[:, 1, :, :])

                    score_map = torch.stack(score_maps).sum(dim=0)
                    modality_metrics[modality]['seg_final'].append(score_map)
                    modality_metrics[modality]['gt_mask_list'].append(mask[idx:idx + 1].squeeze(1))

    # Calculate metrics for each modality
    results = {}

    # First concatenate all scores across modalities
    all_det_scores = {}
    all_seg_scores = {}
    all_gt_list = {}
    all_gt_mask_list = {}

    for modality in modality_metrics:
        metrics = modality_metrics[modality]
        if len(metrics['gt_list']) > 0:
            # Concatenate detection scores and ground truth
            all_det_scores[modality] = torch.cat(metrics['det_final'])
            all_gt_list[modality] = torch.cat(metrics['gt_list'])

            # Concatenate segmentation scores and ground truth if available
            if len(metrics['seg_final']) > 0:
                all_seg_scores[modality] = torch.cat(metrics['seg_final'])
                all_gt_mask_list[modality] = torch.cat(metrics['gt_mask_list'])

    # Combine all detection scores and normalize globally
    all_det_concat = torch.cat([scores for scores in all_det_scores.values()])
    det_min = all_det_concat.min()
    det_max = all_det_concat.max()

    overall_auc = 0
    overall_pauc = 0
    valid_modality_count = 0

    # Initialize torchmetrics AUROC calculators for each modality
    det_auroc_calculators = {
        modality: torchmetrics.AUROC(task='binary').to(device)
        for modality in modality_metrics.keys()
    }
    seg_auroc_calculators = {
        modality: torchmetrics.AUROC(task='binary').to(device)
        for modality in modality_metrics.keys()
    }
    for modality in modality_metrics:
        if modality in all_det_scores:
            # Normalize using global min/max
            det_scores = (all_det_scores[modality] - det_min) / (det_max - det_min + 1e-4)
            auc = det_auroc_calculators[modality](det_scores, all_gt_list[modality])
            auc = auc.item()
            # Handle segmentation if available
            if modality in all_seg_scores:
                # Combine all segmentation scores and normalize globally
                all_seg_concat = torch.cat([scores for scores in all_seg_scores.values()])
                seg_min = all_seg_concat.min()
                seg_max = all_seg_concat.max()

                seg_scores = (all_seg_scores[modality] - seg_min) / (seg_max - seg_min + 1e-4)
                pauc = seg_auroc_calculators[modality](seg_scores.flatten(), all_gt_mask_list[modality].flatten())
                pauc = pauc.item()
            else:
                pauc = 0.0

            results[modality] = {'AUC': auc, 'pAUC': pauc}
            print(f'{modality} - AUC: {round(auc, 4)}, pAUC: {round(pauc, 4)}')

            overall_auc += results[modality]['AUC']
            overall_pauc += results[modality]['pAUC']
            valid_modality_count += 1
    # Clean up any remaining calculators
    for modality in list(det_auroc_calculators.keys()):
        del det_auroc_calculators[modality]
    for modality in list(seg_auroc_calculators.keys()):
        del seg_auroc_calculators[modality]
    del det_auroc_calculators
    del seg_auroc_calculators
    torch.cuda.empty_cache()
    # Calculate average metrics
    print("modality count:", valid_modality_count)
    avg_auc = overall_auc / valid_modality_count if valid_modality_count > 0 else 0
    if args.setup =="few":
        avg_pauc = overall_pauc
        total_score = avg_auc + 0.5 * overall_pauc
    else:
        avg_pauc = overall_pauc
        total_score = avg_auc + avg_pauc

    print(f'Average - AUC: {round(avg_auc, 4)}, pAUC: {round(avg_pauc, 4)}')

    return total_score, avg_auc, avg_pauc, sim_text, results


if __name__ == '__main__':
    torch.cuda.empty_cache()
    main()


