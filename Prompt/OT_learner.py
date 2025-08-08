import os.path as osp

import torch
import torch.nn as nn

from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from CLIP.tokenizer import SimpleTokenizer,tokenize

use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")


class TextEncoder(nn.Module):
    def __init__(self, clip_model):

        super().__init__()

        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection


    def forward(self, prompts, tokenized_prompts):

        x = prompts + self.positional_embedding
        x = x.permute(1, 0, 2)  # NLD -> LND
        # fixme PLOT++ is         x = self.transformer(x)
        x,_,_ = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class MultiModalPromptLearner(nn.Module):
    # def __init__(self, cfg, classnames, clip_model):
    def __init__(self,
                classnames,
                n_ctx, # prompt max len
                clip_model,
                ctx_init_flag,  # start from template or not
                N,  # the number of our text prompts
                 ):
        super().__init__()
        dtype =  torch.float32
        ctx_dim = clip_model.ln_final.weight.shape[0]
        n_cls = 1 # say how many class we have, in AD always 2, but since i am using separate ones, 1

        self.N = N
        if N ==8:
            template_dict = {
                'AD': ["a photo of a", "this is a photo", "this is picture of", "one picture of a", "a picture of a", "this is a picture", "this is structure of a ", "one image of a"]
            }
        elif N ==4:
            template_dict = {
                'AD': ["a photo of a", "this is a photo", "this is picture of", "one picture of a"]
            }
        elif N == 2:
            template_dict = {
                'AD': ["a photo of a", "this is a photo"]
            }
        if ctx_init_flag:
            ctx_list = template_dict["AD"]
            ctx_vectors_list = []
            prompt_prefix_list = []

            for i in range(N):
                ctx_init = ctx_list[i].replace("_", " ")
                prompt = tokenize(ctx_init).to(device)
                with torch.no_grad():
                    embedding = clip_model.token_embedding(prompt).type(dtype)
                ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
                ctx_vectors_list.append(ctx_vectors)
                prompt_prefix = ctx_init
                prompt_prefix_list.append(prompt_prefix)
            ctx_vision_vectors = torch.empty(4, 2, 1024, dtype=dtype)
            nn.init.normal_(ctx_vision_vectors, std=0.02)
            ctx_vectors = torch.stack(ctx_vectors_list)

        else:
            ctx_vectors = torch.empty(N, n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)  # parameters of text prompt to be learned
        self.ctx_vision = nn.Parameter(ctx_vision_vectors)  # parameters of vision prompt to be learned
        _tokenizer = SimpleTokenizer()

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        prompt_list = []
        if ctx_init_flag:
            for i in range(N):
                prompt_prefix = prompt_prefix_list[i]
                prompts = [prompt_prefix + " " + classnames[i] + "."]  # 100
                tokenized_prompts = torch.cat([tokenize(p) for p in prompts])  # 100x77
                prompt_list.append(tokenized_prompts)
            tokenized_prompts = torch.cat(prompt_list).to(device)
        else:
            tokenized_prompts = torch.cat([tokenize(p) for p in prompts])  # (n_cls, n_tkn)
            tokenized_prompts = tokenized_prompts.repeat(N, 1).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        if ctx.dim() == 3:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1, -1)
        ctx = ctx.permute(1, 0, 2, 3)  # N 100 16 512
        ctx = ctx.contiguous().view(self.N * self.n_cls, self.n_ctx, ctx.shape[3])
        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )
        return prompts

    def forward(self):

        ctx = self.ctx
        ctx_vision = self.ctx_vision
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)

        return prompts, ctx_vision  # pass here original, as for visual 768 is required

class PromptMaker_OT(nn.Module):

    def __init__(self,
                 prompts,
                 clip_model,
                 n_ctx: int=8,  # prompt max len
                 init_prompt = False,
                 text_prompt_num = 1,
                 ):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(
                classnames= prompts, # classes in AD it is always [normal, abnormal]
                n_ctx=n_ctx, # prompt max len
                clip_model = clip_model,
                ctx_init_flag= init_prompt,  # start from template or not
                N= text_prompt_num,  # the number of our text prompts
                 )
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)

    def forward(self):
        prompts, vision_prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts).contiguous().view(self.prompt_learner.N, self.prompt_learner.n_cls, 768)
        text_feature_normal_learning = text_features.mean(dim=0)
        text_features = F.normalize(text_features, dim=2)
        text_feature_normal_learning = F.normalize(text_feature_normal_learning, dim=1)
        return text_features, text_feature_normal_learning, vision_prompts

