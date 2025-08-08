import torch
from torch import nn


class MFCFC(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        super(MFCFC, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.norm1 = nn.InstanceNorm1d(c_in)
        self.fc2 = nn.Sequential(
            nn.Linear(bottleneck, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(bottleneck, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.fc_res = nn.Sequential(
            nn.Linear(bottleneck, c_in, bias=False),
            nn.LeakyReLU(inplace=False)
        )
    def forward(self, x):
        x = self.fc1(x)
        res = self.fc_res(x)
        x = self.norm1(x)
        y = self.fc2(x)
        z = self.fc3(x)
        return y, z, res

class CLIP_Inplanted(nn.Module):
    def __init__(self, args, clip_model):
        super().__init__()
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.features = args.features_list
        # self.logit_scale = clip_model.logit_scale.exp()
        self.logit_scale = 100.0

        # optimal transport parameters
        self.eps = 0.1
        self.max_iter = 100
        self.thresh = 0.001
        self.strategy= args.prompt_strategy
        self.N = args.N
        self.partial = args.partial

        ###################
        # adapters set up #
        ###################
        if args.visionA == "MFCFC":
            self.det_adapters = nn.ModuleList([MFCFC(1024, bottleneck=768) for i in range(len(self.features))])
            print("MFCFC")
        else:
            raise RuntimeError("Implement the adapter type first")


    def Sinkhorn(self, K, u, v):
        r = torch.ones_like(u)
        c = torch.ones_like(v)
        thresh = self.thresh
        for i in range(self.max_iter):
            r0 = r
            r = u / torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
            c = v / torch.matmul(K.permute(0, 2, 1).contiguous(), r.unsqueeze(-1)).squeeze(-1)
            err = (r - r0).abs().mean()
            if err.item() < thresh:
                break

        T = torch.matmul(r.unsqueeze(-1), c.unsqueeze(-2)) * K

        return T

    def entropic_COT_fast(self, a, b, M, reg, numItermax=100, stopThr=1e-9, verbose=False, log=False):
        """
        modify from ot.partial.entropic_partial_wasserstein in torch version

        """
        dx = torch.ones_like(a)
        dy = torch.ones_like(b)

        log_e = {'err': []}
        stopThr = self.thresh

        # K = torch.exp(M / (-reg))
        K = M

        Kp = torch.matmul(torch.diag_embed(1 / a, dim1=1), K)
        Kq = torch.matmul(torch.diag_embed(1 / b, dim1=1), K.permute(0, 2, 1))

        err, cpt = 1, 0
        u = dx
        v = dy
        while (cpt < numItermax):

            v0 = v
            temp = torch.div(dx, torch.matmul(Kp, v.unsqueeze(-1)).squeeze(-1))
            u = torch.minimum(temp, dx)
            v = torch.div(dy, torch.matmul(Kq, u.unsqueeze(-1)).squeeze(-1))

            cpt = cpt + 1
            err = (v - v0).abs().mean()
            if err.item() < stopThr:
                break
        Kprev = torch.matmul(torch.diag_embed(u, dim1=1), K)
        Kprev = torch.matmul(Kprev, torch.diag_embed(v, dim1=1))
        if log:
            return Kprev, log_e
        else:
            return Kprev

    def forward(self, x, text_OT, text_normal):
        batch_size = x.shape[0] # x: [batchsize, 3,240,240]
        # Applies a convolution (the “patchify” step)
        x = self.image_encoder.conv1(x)  # x: [batch_size, 1024,17,17]
        # Reshapes and permutes the feature map so that x has shape [B, num_patches, D].
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)  # x: [batch, 289, 1024]
        # create class token and add it to the x
        x = torch.cat( [self.image_encoder.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1) # x: [batch, 290, 1024]
        # Adds a learnable positional embedding to every token
        x = x + self.image_encoder.positional_embedding.to(x.dtype) #x: [batch, 290, 1024]
        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)
        x = x.permute(1, 0, 2)  # x:[290, batch, 1024]
        ########################################################################################
        scores_normal = []
        scores_OT = []
        seg_scores_normal = []
        seg_scores_OT = []
        for i in range(24):
            if i + 1 == 12:
                x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
                # attn_out.append(attn)
            else:
                x, attn_map = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
            if (i + 1) in self.features:
                det_feats, seg_feats, res= self.det_adapters[self.features.index(i + 1)](x)
                x = 0.8 * x + 0.2 * res

                det_feats = det_feats.permute(1, 0, 2)
                seg_feats = seg_feats.permute(1, 0, 2)

                det_feats = det_feats[:, 1:, :]
                seg_feats = seg_feats[:, 1:, :]

                det_feats = det_feats / det_feats.norm(dim=-1, keepdim=True)
                seg_feats = seg_feats / seg_feats.norm(dim=-1, keepdim=True)

                ################
                #  similarity  #
                ################
                if self.strategy in ['tradeoff', 'ot']:
                    # OT similarity
                    sim = torch.einsum('mbd,ncd->mnbc', det_feats,
                                       text_OT).contiguous()  # [batch size, number_of_texts, image_channels(289) + num_vision_prompts, txt_channels(2)]

                    sim = sim.view(289, self.N, batch_size * 2)
                    xx = torch.zeros(batch_size * 2, 289, dtype=sim.dtype, device=sim.device).fill_(1. / 289)

                    sim = sim.permute(2, 0, 1)  # [batch_size * 2 , num_vision_prompts + 289, number_of_text_prompts]
                    wdist = 1.0 - sim
                    yy = torch.zeros(batch_size * 2, self.N, dtype=sim.dtype, device=sim.device).fill_(self.partial / self.N)

                    with torch.no_grad():
                        KK = torch.exp(-wdist / self.eps)
                        if self.partial == 1.0 :
                            T = self.Sinkhorn(KK, xx, yy)
                        else:
                            T = self.entropic_COT_fast(xx, yy, KK, 0.01, numItermax=self.max_iter)
                    if torch.isnan(T).any():
                        raise RuntimeError("T is nan")

                    sim_op = torch.sum(T * sim, dim=(1, 2))
                    sim_op = sim_op.contiguous().view(batch_size, 2)
                    logit_OT = self.logit_scale * sim_op
                    scores_OT.append(logit_OT)
                    #####################
                    #  seg part         #
                    #####################
                    sim_seg = torch.einsum('mbd,ncd->mnbc', seg_feats,
                                           text_OT).contiguous()  # [batch size, number_of_texts, image_channels(289) + num_vision_prompts, txt_channels(2)]

                    sim_seg = sim_seg.view(289, self.N, batch_size * 2)
                    xxx = torch.zeros(batch_size * 2, 289, dtype=sim.dtype, device=sim.device).fill_(1.0 / 289)

                    sim_seg = sim_seg.permute(2, 0, 1)  # [batch_size * 2 , num_vision_prompts + 289, number_of_text_prompts]
                    wdist_seg = 1.0 - sim_seg
                    yyy = torch.zeros(batch_size * 2, self.N, dtype=sim.dtype, device=sim.device).fill_(self.partial/ self.N)

                    with torch.no_grad():
                        KKK = torch.exp(-wdist_seg / self.eps)
                        if self.partial == 1.0 :
                            TTT = self.Sinkhorn(KKK, xxx, yyy)
                        else:
                            TTT = self.entropic_COT_fast(xxx, yyy, KKK, 0.01, numItermax=self.max_iter)
                    if torch.isnan(T).any():
                        raise RuntimeError("T is nan")

                    sim_op_seg = torch.sum(TTT * sim_seg, dim=2)
                    sim_op_seg = sim_op_seg.contiguous().view(batch_size, 289, 2)
                    seg_scores_OT.append(sim_op_seg)

                if self.strategy in ['normal', 'tradeoff', 'fix']:
                    logits_normal = det_feats @ text_normal.T
                    logit_normal_f = self.logit_scale * logits_normal
                    scores_normal.append(logit_normal_f)
                    seg_scores_normal.append(self.logit_scale * (seg_feats @ text_normal.T))


        return scores_normal, scores_OT, seg_scores_normal, seg_scores_OT
