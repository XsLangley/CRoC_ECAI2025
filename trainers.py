import torch
import os
import numpy as np
import time
from dgl.dataloading import (
    DataLoader,
    MultiLayerFullNeighborSampler,
)
import utils
import dataloading
import copy


class GNNTrainer():
    '''
    Basic trainer for GNNs
    '''
    def __init__(self, g, model, params) -> None:
        self.g = g
        self.model = model
        self.params = params
        self.model.to(self.params['device'])
        self.tr_nid = self.g.ndata['train_mask'].nonzero().squeeze()
        self.val_nid = self.g.ndata['val_mask'].nonzero().squeeze()
        self.tt_nid = self.g.ndata['test_mask'].nonzero().squeeze()
        self.ulb_mask = ~self.g.ndata['train_mask']  # unlabeled nodes mask
        self.labels = self.g.ndata['label']

        self.pred_labels = torch.zeros_like(self.labels)
        self.pred_labels[self.tr_nid] = self.labels[self.tr_nid]
        self.pred_labels[self.ulb_mask] = (torch.rand(len(self.pred_labels[self.ulb_mask])) > 0.5).long()
        self.embs = None

        # build datalaoders
        self.build_loaders()

        self.loss_fn = torch.nn.CrossEntropyLoss()
        # self.loss_fn = torch.nn.NLLLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params['lr'], weight_decay=self.params['wd'])

        self.best_val_loss = float('inf')
        self.best_tt_loss = float('inf')
        self.best_val_auc = 0
        self.best_tt_auc = 0
        self.best_val_metrics = None
        self.best_tt_metrics = None
        self.best_epoch = 0

        # set model save path
        self.model_path = os.path.join('exp', self.params['split'], self.params['model'], self.params['dataset'], 'checkpoints', 'ckpt_{}.pth'.format(self.params['run']))

        print('The index list of abnormal nodes:', torch.arange(self.g.num_nodes())[self.g.ndata['train_mask'] & (self.g.ndata['label'] == 1)].numpy().tolist())
    
    def build_loaders(self):
        train_dataset = dataloading.DSDataset(self.g)
        self.train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=self.params['bs'], shuffle=True, drop_last=False, num_workers=4)

        sampler = MultiLayerFullNeighborSampler(1)
        self.eval_dataloader = DataLoader(self.g, torch.arange(self.g.num_nodes()), sampler, batch_size=10 * self.params['bs'], shuffle=False, drop_last=False, num_workers=4)
    
    def train(self):
        
        for e in range(1, self.params['n_epoch'] + 1):
            print('Epoch {:d}'.format(e))
            ep_tr_metrics, ep_tr_tc = self.train_epoch()
            if e % 1 == 0:
            # if e >= 50:
                ep_val_metrics, ep_val_tc = self.eval_epoch()
                if ep_val_metrics['auc'] > self.best_val_auc:
                    self.best_val_auc = ep_val_metrics['auc']
                    self.best_val_loss = ep_val_metrics['loss']
                    self.best_val_metrics = ep_val_metrics
                    self.best_epoch = e
                    self.save_model()

                
        
        # testing
        ep_tt_metrics, ep_tt_tc = self.eval_epoch(mode='test')
        self.best_tt_loss = ep_tt_metrics['loss']
        self.best_tt_metrics = ep_tt_metrics
        print('Testing results:\n', ep_tt_metrics)
        

        return self.best_val_metrics, self.best_tt_metrics
    
    def sample_ulb(self, n):
        '''
        sample a set of unlabeled nodes
        '''
        ulb_nids = torch.arange(self.g.num_nodes())[self.ulb_mask]
        premute_idx = torch.randperm(len(ulb_nids))
        return ulb_nids[premute_idx[:n]]

    def sample_nids(self, n):
        '''
        random sample a set of nodes for feature shuffling
        '''
        return torch.randperm(self.g.num_nodes())[:n]
  
    def train_epoch(self):
        tic = time.time()
        self.model.train()
        ep_loss = []
        ep_raw_ce = []
        ep_shuf_ce = []
        ep_ctr = []
        ep_preds = []
        ep_labels = []
        
        self.train_dataloader.dataset.resample()  # resample nodes for training
        for i, (batch_neg_nids, batch_neg_y, batch_pos_nids, batch_pos_y) in enumerate(self.train_dataloader):
            
            batch_neg_nids = batch_neg_nids.squeeze()
            batch_neg_y = batch_neg_y.squeeze()
            batch_pos_nids = batch_pos_nids.squeeze()
            batch_pos_y = batch_pos_y.squeeze()
            batch_lb_nids = torch.cat((batch_neg_nids, batch_pos_nids))
            batch_lb_y = torch.cat((batch_neg_y, batch_pos_y)).to(self.params['device'])
            batch_ulb_nids = self.sample_ulb(self.params['q'])
            
            batch_nids = torch.cat((batch_neg_nids, batch_pos_nids, batch_ulb_nids))
            # generate blocks
            input_nids, _, blocks = utils.sample_blocks(self.g, batch_nids, self.params['n_neb'])
            blocks = [b.to(self.params['device']) for b in blocks]
            
            # raw node features
            batch_raw_feat = self.g.ndata['feat'][input_nids]
            # feature shuffling
            alpha = self.params['alpha']
            batch_shuf_feat = alpha * batch_raw_feat + (1 - alpha) * self.g.ndata['feat'][self.sample_nids(len(batch_raw_feat))] # mix shuffle
            
            batch_raw_x = batch_raw_feat.to(self.params['device'])
            batch_shuf_x = batch_shuf_feat.to(self.params['device'])
            batch_raw_scores, batch_raw_embs = self.model(blocks, batch_raw_x)
            batch_shuf_scores, batch_shuf_embs = self.model(blocks, batch_shuf_x)

            # cross-entropy loss
            batch_raw_ce = self.loss_fn(batch_raw_scores[:len(batch_lb_y)], batch_lb_y)
            batch_shuf_ce = self.loss_fn(batch_shuf_scores[:len(batch_lb_y)], batch_lb_y)
            

            # contrastive loss: apply contrastive learning within a set of nodes.
            # positive pairs logits for constrastive learning
            batch_pos_raw_embs = batch_raw_embs[len(batch_lb_y):]
            batch_pos_shuf_embs = batch_shuf_embs[len(batch_lb_y):]
            n_ctr_pos, ndim = batch_pos_raw_embs.shape
            batch_pos_ctr_logits = torch.bmm(batch_pos_raw_embs.view(n_ctr_pos, 1, ndim), batch_pos_shuf_embs.view(n_ctr_pos, ndim, 1))

            # negative logits for contrastive learning
            # random sample neg instances from sampled unlabeled nodes
            batch_ctr_neg_idx = torch.cat([torch.randperm(len(batch_pos_raw_embs)) for _ in range(self.params['k'])], dim=0).view(self.params['k'], n_ctr_pos).transpose(0, 1)
            batch_neg_ctr_embs = batch_pos_raw_embs[batch_ctr_neg_idx].transpose(1, 2)
            batch_neg_ctr_logits = torch.bmm(batch_pos_raw_embs.view(n_ctr_pos, 1, ndim), batch_neg_ctr_embs)

            # compute InfoNCE loss
            batch_ctr_logits = torch.cat((batch_pos_ctr_logits, batch_neg_ctr_logits), dim=-1).squeeze()
            temp = 2
            batch_ctr_loss = self.loss_fn(batch_ctr_logits / temp, torch.zeros(n_ctr_pos).long().to(self.params['device']))


            # backward
            self.optimizer.zero_grad()
            batch_loss = batch_raw_ce + self.params['gamma'] * batch_shuf_ce + self.params['eta'] * batch_ctr_loss
            batch_loss.backward()
            self.optimizer.step()

            ep_raw_ce.append(batch_raw_ce.detach().item())
            ep_shuf_ce.append(batch_shuf_ce.detach().item())
            ep_ctr.append(batch_ctr_loss.detach().item())
            ep_loss.append(batch_loss.detach().item())
            ep_preds.append(batch_raw_scores[:len(batch_lb_y)].detach().cpu())
            ep_labels.append(batch_lb_y.detach().cpu())
        
        ep_raw_ce = np.mean(ep_raw_ce).item()
        ep_shuf_ce = np.mean(ep_shuf_ce).item()
        ep_ctr = np.mean(ep_ctr).item()
        ep_loss = np.mean(ep_loss).item()
        ep_preds = torch.cat(ep_preds, dim=0)
        ep_labels = torch.cat(ep_labels, dim=0)

        # compute metrics
        metrics = utils.cal_metrics(ep_preds, ep_labels)  
        metrics.update({'loss': ep_loss})
        toc = time.time()
        tc = toc - tic  # time cost

        print('Training loss: {:.4f}, time cost: {:.4f}s'.format(metrics['loss'], tc))
        print('Raw CE: {:.4f}, Shuf CE: {:.4f}, Ctr: {:.4f}'.format(ep_raw_ce, ep_shuf_ce, ep_ctr))
        return metrics, tc

    def eval_epoch(self, mode='val'):
        tic = time.time()
        
        if mode == 'val':
            eval_model = self.model
        else:
            eval_model = copy.deepcopy(self.model)
            eval_model.load_state_dict(torch.load(self.model_path))
        eval_model.to(self.params['device'])
        eval_model.eval()
        if self.g.num_nodes() > 10000:
            pred_scores, embs = eval_model.inference(self.g.ndata['feat'].to(self.params['device']), self.eval_dataloader)
        else:
            pred_scores, embs = eval_model(self.g.to(self.params['device']), self.g.ndata['feat'].to(self.params['device']))
        eval_nids = self.val_nid if mode == 'val' else self.tt_nid
        eval_preds = pred_scores[eval_nids]
        eval_labels = self.labels[eval_nids].to(self.params['device'])
        eval_loss = self.loss_fn(eval_preds, eval_labels).cpu().item()
        
        # compute metrics
        metrics = utils.cal_metrics(eval_preds, eval_labels)
        metrics.update({'loss': eval_loss})
        self.embs = embs.detach().cpu()

        toc = time.time()
        tc = toc - tic  # time cost
  
        # log metrics
        if mode == 'val':
            print('Validation loss: {:.4f}, time cost: {:.4f}s'.format(metrics['loss'], tc))
            print('Validation results:\n', metrics)
        else:
            print('Testing loss: {:.4f}, time cost: {:.4f}s'.format(metrics['loss'], tc))
            print('Testing results:\n', metrics)

        return metrics, tc
    
    def save_model(self):
        save_folder = os.path.join('exp', self.params['split'], self.params['model'], self.params['dataset'], 'checkpoints')
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        ckpname = 'ckpt_{}.pth'.format(self.params['run'])
        # format: exp/{split}/{model}/{dataset}/checkpoints/{ts}_{seed}.pth
        save_path = os.path.join(save_folder, ckpname)
        torch.save(self.model.state_dict(), save_path)
