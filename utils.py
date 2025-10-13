import numpy as np
from sklearn.metrics import f1_score, accuracy_score, recall_score, roc_auc_score, average_precision_score, precision_score, precision_recall_curve
import torch
from collections import OrderedDict
import os
import dgl


def find_best_f1(probs, labels):
    '''
    copy from ConsisGAD
    '''
    best_f1, best_thre = -1., -1.
    thres_arr = np.linspace(0.05, 0.95, 19)
    for thres in thres_arr:
        preds = np.zeros_like(labels)
        preds[probs > thres] = 1
        mf1 = f1_score(labels, preds, average='macro')
        if mf1 > best_f1:
            best_f1 = mf1
            best_thre = thres
    return best_f1, best_thre


def cal_metrics(logits, labels):
    '''
    calculate metrics
    logits: a tensor of shape (n_nodes, n_classes)
    labels: a tensor of shape (n_nodes,)
    threshold: a float, use it to binarize the logits
    '''
    logits = logits.softmax(dim=-1)

    logits = logits.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    macf1, best_thre = find_best_f1(logits[:, 1], labels)
    pred = (logits[:, 1] > best_thre).astype(int)
    acc = accuracy_score(labels, pred)
    auc = roc_auc_score(labels, logits[:, 1])
    recall = recall_score(labels, pred)
    prec = precision_score(labels, pred)
    micf1 = 2 * (prec * recall) / (prec + recall + 1e-20)
    ap = average_precision_score(labels, logits[:, 1])
    
    return OrderedDict({'acc': acc, 'auc': auc, 'micro-f1': micf1, 'macro-f1': macf1, 'recall': recall, 'prec': prec, 'ap': ap})


def update_info_dict(args, info_dict):
    info_dict.update(args.__dict__)
    info_dict.update({'device': torch.device('cpu') if args.gpu == -1 else torch.device('cuda:{}'.format(args.gpu)),})
    
    return info_dict


def set_random_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-gpu
    torch.backends.cudnn.deterministic = True


def record_results(best_val, best_tt, params):
    '''
    record results: add a new row to the results.csv file for each run
    '''
    save_folder = os.path.join('exp', params['split'], params['model'], params['dataset'], 'results')
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    fdir = os.path.join(save_folder, 'results.csv')
    if not os.path.exists(fdir):
        need_title = True
    else:
        need_title = False
    
    with open(fdir, 'a', newline='') as f:
        if need_title:
            f.write(','.join(list(best_tt.keys()) + list(best_val.keys()) + list(params.keys())) + '\n')
        f.write(','.join(['{:.4f}'.format(best_tt[k]) for k in best_tt.keys()] + ['{:.4f}'.format(best_val[k]) for k in best_val.keys()] + [str(params[k]) for k in params.keys()]) + '\n')


def sample_blocks(g, seed_nodes, fanouts):
    '''
    sample neighbors from graph, return dgl blocks
    g: a dgl graph
    seed_nodes: a list of nodes to start the sampling
    fanouts: a list of fanouts for each layer
    '''
    blocks = []
    output_nodes = seed_nodes
    for fanout in reversed(fanouts):
        # extract the marginal graph
        sg = g.sample_neighbors(seed_nodes, fanout)
        # sg = dgl.remove_self_loop(sg)
        # sg = dgl.add_self_loop(sg)  # make sure that each node have a self-loop link (for GCN and GAT)
        sgb = dgl.to_block(sg, seed_nodes)
        seed_nodes = sgb.srcdata[dgl.NID]
        blocks.insert(0, sgb)
        input_nodes = seed_nodes
    return input_nodes, output_nodes, blocks

