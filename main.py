import argparse
import os
import sys
import models
import torch
import utils
import preprocess as preprocess
import datetime
import trainers
import numpy as np

def main(args):
    
    cur_ts = datetime.datetime.now().strftime('%Y%m%d%H%M')

    # go through multiple runs
    val_results = []
    tt_results = []
    for i in range(args.n_run):
        
        # load data
        g, params = preprocess.load_dataset(args.dataset, args.split, seed=i,)
        # update params
        params = utils.update_info_dict(args, params)
        params['ts']= cur_ts
        params['tags'] = params['tags'].strip().split(',')
        params['n_neb'] = list(map(int, params['n_neb'].strip().split(','))) if params['n_neb'] else [-1] * params['n_layer']
        params['run'] = i

        # initialize a model
        if args.dataset in ['yelp', 'amazon']:
            model = getattr(models, args.model)(params)
        else:
            model = getattr(models, args.model + '_Large')(params)
        print(model)
        print('Number of parameters: {}'.format(sum(p.numel() for p in model.parameters())))
        model = model.to(params['device'])

        # initialize a trainer
        trainername = 'GNNTrainer'
        trainer = getattr(trainers, trainername)(g, model, params=params)
        
        print(params)
        best_val_metrics, best_tt_metrics = trainer.train()
        val_results.append(best_val_metrics)
        tt_results.append(best_tt_metrics)
        # record results
        utils.record_results(best_val_metrics, best_tt_metrics, params)
    
    # print averaged result
    print('Average validation results:')
    val_avg = {'val {}'.format(k): np.mean([r[k] for r in val_results]) for k in val_results[0].keys()}
    [print('{}: {:.4f}'.format(k, v)) for k, v in val_avg.items()]
    print('Average testing results:')
    tt_avg = {'tt {}'.format(k): np.mean([r[k] for r in tt_results]) for k in tt_results[0].keys()}
    [print('{}: {:.4f}'.format(k, v)) for k, v in tt_avg.items()]

        

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='main script for GAD')
    parser.add_argument('--dataset', type=str, default='yelp', help='dataset name')
    parser.add_argument('--n_run', type=int, default=10)
    parser.add_argument('--model', type=str, default='CRoCGIN', help='model name')
    parser.add_argument('--n_layer', type=int, default=2)
    parser.add_argument('--n_neb', type=str, default='10,5')
    parser.add_argument('--hid_dim', type=int, default=64)
    parser.add_argument('--bn', action='store_true', default=False)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--n_epoch', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--wd', type=float, default=0)
    parser.add_argument('--bs', type=int, default=1024)
    parser.add_argument('--alpha', type=float, default=0)
    parser.add_argument('--gamma', type=float, default=1)
    parser.add_argument('--eta', type=float, default=0.5)
    parser.add_argument('--q', type=int, default=10240, help='Number of unlabeled nodes used for each batch of training.')
    parser.add_argument('--k', type=int, default=10, help='Number of negative pairs for contrastive learning.')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--split', type=str, default='0.01,0.33_0.67')
    parser.add_argument('--tags', type=str, default='debug', help='tags for a wandb run; separated by comma')
    args = parser.parse_args()
    main(args)