import torch
from torch import nn
from Prompt.OT_learner import PromptMaker_OT
from utils import fix_prompt_ablation


REAL_NAME = {'all': 'medical image', 'Brain': 'Brain', 'Liver':'Liver', 'Retina_RESC':'retinal OCT', 'Chest':'Chest X-ray film', 'Retina_OCT2017':'retinal OCT', 'Histopathology':'histopathological image'}


class PromptChooser(nn.Module):
    def __init__(self,
                 clip_model,
                 args,
                 device
                 ):
        super(PromptChooser, self).__init__()
        self.text_mood = args.text_mood
        self.lr =  args.learning_rate
        if self.text_mood == 'fix':
            print('fix text')
            with torch.cuda.amp.autocast(), torch.no_grad():
                self.text_features_fix = fix_prompt_ablation(clip_model, args, device)

        elif self.text_mood == 'learnable':
            prompt_normal = ['normal {}', 'flawless {}', 'perfect {}', 'healthy {}']
            prompt_abnormal = ['damaged {}', 'pathological {}', 'abnormal {}', '{} with visible anomalies']

            prompt_state = [prompt_normal, prompt_abnormal]
            # Create the dictionary that will store the lists for 'normal' and 'abnormal'
            prompted_state = {'normal': [], 'abnormal': []}
            if args.setup !="zero":
                objective_term = args.obj
            else:
                print("all obj")
                objective_term = "all"
            for i in range(len(prompt_state)):
                if i == 0:  # First part (normal)
                    prompted_state['normal'].extend([state.format(objective_term) for state in prompt_state[i]])
                elif i == 1:  # Second part (abnormal)
                    prompted_state['abnormal'].extend([state.format(objective_term) for state in prompt_state[i]])

            self.prompt_maker_OT_normal = PromptMaker_OT(
                 prompts= prompted_state["normal"],
                 clip_model = clip_model,
                 n_ctx = args.n_ctx,  # prompt max len not useful
                 init_prompt = True,
                 text_prompt_num = args.N,
                 ).to(device)
            self.prompt_maker_OT_abnormal = PromptMaker_OT(
                 prompts= prompted_state["abnormal"],
                 clip_model = clip_model,
                 n_ctx = args.n_ctx,  # prompt max len not useful
                 init_prompt = True,
                 text_prompt_num = args.N,
                 ).to(device)
        else:
            raise RuntimeError("no such a prompt...")

    def forward(self):
        if self.text_mood == 'fix':
            return self.text_features_fix, self.text_features_fix
        elif self.text_mood == 'learnable':
            text_OT_N, text_mean_N, _ = self.prompt_maker_OT_normal()
            text_OT_AB, text_mean_AB, _ = self.prompt_maker_OT_abnormal()
            return torch.cat([text_OT_N, text_OT_AB], dim=1), torch.cat([text_mean_N, text_mean_AB], dim=0),
        else:
            return None

    def save_prompt(self, save_dict):
        # Add text-related components based on text_mood
        if self.text_mood == 'fix':
            save_dict['text_features_fix'] = self.text_features_fix
        elif self.text_mood == 'learnable':
            save_dict['prompt_maker_OT_N'] = self.prompt_maker_OT_normal.prompt_learner.state_dict()
            save_dict['prompt_maker_OT_AB'] = self.prompt_maker_OT_abnormal.prompt_learner.state_dict()
        return save_dict