import numpy as np
import torch
import torch.nn as nn
import dgl
from dgl.nn import SAGEConv, GINConv



class SAGE(nn.Module):
    '''
    SAGE with MLP
    the forward/ inference function will store the learned node embeddings before the final mlp layer
    '''
    def __init__(self, params):
        super(SAGE, self).__init__()
        self.params = params
        
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(p=self.params['dropout'])
        # self.activation = nn.LeakyReLU()
        self.activation = nn.ReLU()

        for i in range(self.params['n_layer']):
            in_dim = self.params['in_dim'] if i == 0 else self.params['hid_dim']
            out_dim = self.params['hid_dim']
            self.layers.append(SAGEConv(in_dim, out_dim, aggregator_type='mean'))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())
        self.classifier = nn.Linear(self.params['hid_dim'], self.params['out_dim'])
        
    def forward(self, g, x):
        h = x
        for i, (layer, bn) in enumerate(zip(self.layers, self.bns)):
            block = g[i] if type(g) == list else g
            h = layer(block, h)
            h = bn(h)
            h = self.activation(h)
            h = self.dropout(h)
        
        logits = self.classifier(h)
        
        return logits, h
    
    def inference(self, x, dataloader):
        '''
        inference part: full graph inference layer by layer.
        return all node embeddings.
        dataloader: a dgl dataloader with one-layer fullsampler.
        '''

        with torch.no_grad():
            h = x
            mlp_bs = 10 * dataloader.dataset.batch_size
            
            # gnn layers
            for _, (layer, bn) in enumerate(zip(self.layers, self.bns)):
                new_h = torch.empty(h.shape[0], self.params['hid_dim'], device=h.device)
                
                for input_nodes, output_nodes, blocks in dataloader:
                    batch_h = h[input_nodes].to(self.params['device'])
                    block = blocks[0].to(self.params['device'])
                    batch_h = layer(block, batch_h)
                    batch_h = bn(batch_h)
                    batch_h = self.activation(batch_h)
                    batch_h = self.dropout(batch_h)
                    new_h[output_nodes] = batch_h
                h = new_h
            
            # new_h = []
            logits = torch.empty(x.shape[0], self.params['out_dim'], dtype=x.dtype, device=h.device)
            # predictions
            for i in range(np.ceil(len(h) / mlp_bs).astype(int)):
                batch_h = h[i*mlp_bs: (i+1)*mlp_bs]
                batch_h = self.classifier(batch_h)
                logits[i*mlp_bs: (i+1)*mlp_bs] = batch_h
            
            
        return logits, h


class SAGE_Large(nn.Module):
    '''
    SAGE with MLP;
    The input will first go through a 2-layer MLP;
    Use a 2-layer MLP as the predictor;
    '''
    def __init__(self, params):
        super().__init__()
        self.params = params
        
        # input transformation layers
        self.translayers = nn.ModuleList()
        self.translayers.append(nn.Linear(self.params['in_dim'], self.params['hid_dim']))
        self.translayers.append(nn.Linear(self.params['hid_dim'], self.params['hid_dim']))
        
        # SAGE layers
        self.gnnlayers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(p=self.params['dropout'])
        self.activation = nn.ReLU()
        # self.activation = nn.LeakyReLU()
        for i in range(self.params['n_layer']):
            in_dim = out_dim = self.params['hid_dim']
            self.gnnlayers.append(SAGEConv(in_dim, out_dim, aggregator_type='mean'))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())
        
        # predictor
        self.classifier = nn.ModuleList()
        self.classifier.append(nn.Linear(self.params['hid_dim'], self.params['hid_dim']))
        self.classifier.append(nn.Linear(self.params['hid_dim'], self.params['out_dim']))
        
    def forward(self, g, x):
        h = x
        for layer in self.translayers:
            h = layer(h)
            h = self.activation(h)
            h = self.dropout(h)
        
        for i, (layer, bn) in enumerate(zip(self.gnnlayers, self.bns)):
            block = g[i] if type(g) == list else g
            h = layer(block, h)
            h = bn(h)
            h = self.activation(h)
            h = self.dropout(h)
        
        # store the node embeddings
        emb = h

        # prediction
        for i, layer in enumerate(self.classifier):
            h = layer(h)
            if i < len(self.classifier) - 1:
                h = self.activation(h)
                h = self.dropout(h)
        
        return h, emb
    
    def inference(self, x, dataloader):
        '''
        inference part: full graph inference layer by layer.
        return all node embeddings.
        dataloader: a dgl dataloader with one-layer fullsampler.
        '''

        with torch.no_grad():
            h = x
            # new_h = []
            new_h = torch.empty(x.shape[0], self.params['hid_dim'], dtype=x.dtype, device=h.device)
            # transformation layers
            mlp_bs = 10 * dataloader.dataset.batch_size
            for i in range(np.ceil(len(h) / mlp_bs).astype(int)):
                batch_h = h[i*mlp_bs: (i+1)*mlp_bs]
                for layer in self.translayers:
                    batch_h = layer(batch_h)
                    batch_h = self.activation(batch_h)
                    batch_h = self.dropout(batch_h)
                # new_h.append(batch_h)
                new_h[i*mlp_bs: (i+1)*mlp_bs] = batch_h
            # h = torch.cat(new_h, dim=0)
            h = new_h

            # gnn layers
            for _, (layer, bn) in enumerate(zip(self.gnnlayers, self.bns)):
                new_h = torch.empty_like(h, device=h.device)
                
                for input_nodes, output_nodes, blocks in dataloader:
                    batch_h = h[input_nodes].to(self.params['device'])
                    block = blocks[0].to(self.params['device'])
                    batch_h = layer(block, batch_h)
                    batch_h = bn(batch_h)
                    batch_h = self.activation(batch_h)
                    batch_h = self.dropout(batch_h)
                    new_h[output_nodes] = batch_h
                h = new_h
            
            emb = h
            # new_h = []
            new_h = torch.empty(x.shape[0], self.params['out_dim'], dtype=x.dtype, device=h.device)
            # predictions
            for i in range(np.ceil(len(h) / mlp_bs).astype(int)):
                batch_h = h[i*mlp_bs: (i+1)*mlp_bs]
                for k, layer in enumerate(self.classifier):
                    batch_h = layer(batch_h)
                    if k < len(self.classifier) - 1:
                        batch_h = self.activation(batch_h)
                        batch_h = self.dropout(batch_h)
                # new_h.append(batch_h)
                new_h[i*mlp_bs: (i+1)*mlp_bs] = batch_h
            
            h = new_h
        return h, emb


class RelSAGEConv(nn.Module):
    '''
    SAGEConv with Relation-aware Joint Aggregation;
    aggregation type: mean;
    '''
    def __init__(self, in_dim, edge_dim, out_dim):
        super().__init__()
        self.edge_map = nn.Linear(edge_dim, out_dim, bias=False)
        self.fc_neigh_edge = nn.Linear(in_dim + out_dim, out_dim)  # a layer to merge edge type and neighbor node features

        self.fc_self = nn.Linear(in_dim, out_dim)
        self.activation = nn.ReLU()
    
    def msgfunc(self, edges):
        src_h = edges.src['h']
        efeat = edges.data['type']
        eh = self.edge_map(efeat)
        # ne_feat = torch.cat((src_h, efeat), dim=1)
        ne_feat = torch.cat((src_h, eh), dim=1)
        return {'m': self.activation(self.fc_neigh_edge(ne_feat))}
    
    def forward(self, graph, nfeat):
        '''
        graph: a dgl graph;
        nfeat: node features;
        '''
        with graph.local_scope():
            graph.srcdata['h'] = nfeat
            graph.update_all(self.msgfunc, dgl.function.mean('m', 'neigh'))
            neigh = graph.dstdata['neigh']
            self_feat = self.fc_self(nfeat[:neigh.shape[0]])  # destination features transformation
            out = neigh + self_feat
        return out


class CRoCSAGE(SAGE):
    '''
    GraphSAGE with CRoC;
    '''
    def __init__(self, params):
        super().__init__(params)

        # replace SAGEConv with RelSAGEConv
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(self.params['n_layer']):
            in_dim = self.params['in_dim'] if i == 0 else self.params['hid_dim']
            out_dim = self.params['hid_dim']
            self.layers.append(RelSAGEConv(in_dim, params['n_rel'], out_dim))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())


class CRoCSAGE_Large(SAGE_Large):
    '''
    SAGEPlus with edge relation type as input;
    '''
    def __init__(self, params):
        super().__init__(params)

        # replace SAGEConv with RelSAGEConv
        self.gnnlayers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(self.params['n_layer']):
            in_dim = self.params['hid_dim']
            out_dim = self.params['hid_dim']
            self.gnnlayers.append(RelSAGEConv(in_dim, params['n_rel'], out_dim))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())
        

class GIN(SAGE):
    '''
    GIN with a linear layer as predictor;
    use max aggregator;
    '''
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(self.params['n_layer']):
            in_dim = self.params['in_dim'] if i == 0 else self.params['hid_dim']
            out_dim = self.params['hid_dim']
            lin = nn.Linear(in_dim, out_dim)
            self.layers.append(GINConv(lin, 'max'))   
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())


class GIN_Large(SAGE_Large):
    '''
    GIN with a MLP as input transformer and a MLP as predictor;
    use max aggregator;
    '''
    def __init__(self, params):
        super().__init__(params)
        
        self.gnnlayers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(p=self.params['dropout'])
        self.activation = nn.ReLU()
        for i in range(self.params['n_layer']):
            in_dim = out_dim = self.params['hid_dim']
            lin = nn.Linear(in_dim, out_dim)
            self.gnnlayers.append(GINConv(lin, 'max'))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())


class RelGINConv(nn.Module):
    '''
    GINConv with Relation-aware Joint Aggregation;
    aggregation type: mean;
    '''
    def __init__(self, in_dim, edge_dim, out_dim, apply_func, aggregator_type='max', init_eps=0, learn_eps=False):
        super().__init__()
        self.edge_map = nn.Linear(edge_dim, out_dim, bias=False)
        self.fc_neigh_edge = nn.Linear(in_dim + out_dim, out_dim)  # a layer to merge edge type and neighbor node features

        self.apply_func = apply_func
        self.fc_self = nn.Linear(in_dim, out_dim)
        if aggregator_type not in ("sum", "max", "mean"):
            raise KeyError(
                "Aggregator type {} not recognized.".format(aggregator_type)
            )
        self._aggregator_type = aggregator_type
        # to specify whether eps is trainable or not.
        if learn_eps:
            self.eps = torch.nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))
        self.activation = nn.ReLU()
    
    def msgfunc(self, edges):
        src_h = edges.src['h']
        efeat = edges.data['type']
        eh = self.edge_map(efeat)
        ne_feat = torch.cat((src_h, eh), dim=1)
        return {'m': self.activation(self.fc_neigh_edge(ne_feat))}
    
    def forward(self, graph, nfeat):
        '''
        graph: a dgl graph;
        nfeat: node features;
        '''
        _reducer = getattr(dgl.function, self._aggregator_type)
        with graph.local_scope():
            graph.srcdata['h'] = nfeat
            graph.update_all(self.msgfunc, _reducer('m', 'neigh'))
            neigh = graph.dstdata['neigh']
            self_feat = self.fc_self(nfeat[:neigh.shape[0]])  # destination features transformation
            out = (1 + self.eps) * neigh + self_feat
            if self.apply_func is not None:
                out = self.apply_func(out)
        return out


class CRoCGIN(GIN):
    '''
    GIN with CRoC;
    '''
    def __init__(self, params):
        super().__init__(params)

        # replace GINConv with RelGINConv
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(self.params['n_layer']):
            in_dim = self.params['in_dim'] if i == 0 else self.params['hid_dim']
            out_dim = self.params['hid_dim']
            lin = nn.Linear(out_dim, out_dim)
            self.layers.append(RelGINConv(in_dim, params['n_rel'], out_dim, lin, 'max'))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())


class CRoCGIN_Large(GIN_Large):
    '''
    GIN_Large with edge relation type as input;
    '''
    def __init__(self, params):
        super().__init__(params)

        # replace GINConv with RelSAGEConv
        self.gnnlayers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(self.params['n_layer']):
            in_dim = self.params['hid_dim']
            out_dim = self.params['hid_dim']
            lin = nn.Linear(out_dim, out_dim)
            self.gnnlayers.append(RelGINConv(in_dim, params['n_rel'], out_dim, lin, 'max'))
            bn = False if i == self.params['n_layer'] - 1 else self.params['bn']
            self.bns.append(nn.BatchNorm1d(out_dim) if bn else nn.Identity())
      