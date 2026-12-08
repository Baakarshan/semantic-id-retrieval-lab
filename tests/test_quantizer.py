import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from prepare import panel
from quantizer.balanced import balanced_assign, quantize
from quantizer.model import Quantizer, residual_ratio
from quantizer.train import canonical_paths,fit_neural


class QuantizerTests(unittest.TestCase):
    def test_no_tied_or_future_history(self):
        rows = [(0,i,i+1) for i in range(20)] + [(0,200,15)]
        splits = panel(rows,None)
        for name,chunk in splits.items():
            for row in chunk:
                self.assertLessEqual(len(row['history']),10)
                for i in row['history']:
                    self.assertLess(15 if i==200 else i+1,row['timestamp'])
        self.assertLess(splits['train'][-1]['timestamp'],splits['valid'][0]['timestamp'])
        self.assertLess(splits['valid'][-1]['timestamp'],splits['test'][0]['timestamp'])

    def test_assignment_capacity_and_reproducibility(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(23,5))
        codes=balanced_assign(x,x[:5])
        np.testing.assert_array_equal(codes, balanced_assign(x,x[:5]))
        self.assertLessEqual(np.ptp(np.bincount(codes)),1)

    def test_kmeans_fits_only_train(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(420,36)).astype('float32')
        train=np.arange(400)
        a,_,_=quantize(x,train,lambda *_:None,k=8)
        x[400:]+=5
        b,_,_=quantize(x,train,lambda *_:None,k=8)
        np.testing.assert_array_equal(a[:400],b[:400])
        for col in a[:400].T:
            self.assertEqual(np.bincount(col).min(),50)

    def test_residual_loss_and_paths(self):
        v=torch.ones((3,32),requires_grad=True)
        w=torch.zeros((3,32),requires_grad=True)
        residual_ratio(v,v-w).backward()
        self.assertLess(float(w.grad.mean()),0)
        model=Quantizer(48,k=8)
        x=torch.randn(64,48)
        model.initialize(x)
        loss,mse,idx=model(x,True)
        loss.backward()
        self.assertTrue(torch.isfinite(mse))
        self.assertEqual(tuple(idx.shape),(64,3))
        paths,rate=canonical_paths(np.array([[0,1,2],[0,1,2],[0,2,2]]))
        self.assertEqual(rate,1/3)
        self.assertEqual([p[-1] for p in paths],['<d_0>','<d_1>','<c_2>'])

    def test_validation_checkpoint_resume(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(310,36)).astype('float32')
        train=np.arange(275)
        valid=np.arange(275,310)
        with tempfile.TemporaryDirectory() as tmp, patch('quantizer.train.EPOCHS',20):
            for arm in ('rqvae','nrl'):
                path=Path(tmp)/arm
                path.mkdir()
                a,_,info=fit_neural(x,train,valid,path,'synthetic',arm,False,'cpu')
                b,_,restored=fit_neural(x,train,valid,path,'synthetic',arm,False,'cpu')
                self.assertEqual(info['best_epoch'],restored['best_epoch'])
                self.assertLessEqual(info['epochs'],20)
                np.testing.assert_array_equal(a,b)
