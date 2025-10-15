import numpy as np
import pandas as pd
import torch
import math
import pywt
from scipy.signal import savgol_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from torch.utils.data import Dataset
from sklearn.decomposition import PCA
import os
from scipy.ndimage import median_filter
from numpy.polynomial.polynomial import Polynomial
from scipy.linalg import cho_factor, cho_solve
import random
def seed_everything(seed=53):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
class EnhancedSpectrumDataset(Dataset):
    def __init__(
        self,
        csv_path,
        data_mode='D0',
        mode="train",
        fold_idx=0,  
        n_folds=5,   
        test_ratio=0.2,
        preprocess_methods=None,
        als_a=15,
        als_alpha=0.1,
   
        sg_window=11,
        sg_polyorder=2,
        wavelet='db4',
        wavelet_level=3,
        wavelet_threshold=0.1,
        ma_window=3,
        als_lam=1e4,
        als_p=0.01,
        als_niter=10,
        als_delta=1.0,
        fourier_cutoff=0.1,
        pca_components=None,
    
        msc_ref=None,
        pca_model=None
    ):
        seed_everything(53)
        self.als_a = als_a
        self.als_delta = als_delta
        self.als_alpha = als_alpha
        self.csv_path = csv_path
        self.mode = mode
        self.fold_idx = fold_idx  
        self.n_folds = n_folds    
        self.preprocess_methods = preprocess_methods if preprocess_methods else [] 
        if data_mode=='D0':
            self.data_original = pd.read_csv(csv_path, header=0)
            self.data_original = self.data_original.sample(frac=1,random_state=53).reset_index(drop=True)
        elif data_mode=='D1':
             self.data_original = pd.read_csv(csv_path, header=0)
             self.data_original = self.data_original.sample(frac=1,random_state=53).reset_index(drop=True)
        elif data_mode=='D2':
            self.data_original = pd.read_csv(csv_path, header=0)
            self.data_original = self.data_original.sample(frac=1,random_state=53).reset_index(drop=True)
        
        self.len_data = len(self.data_original.index)
        
        fold_size = self.len_data // n_folds
        test_start = fold_idx * fold_size
        test_end = (fold_idx + 1) * fold_size if fold_idx != n_folds - 1 else self.len_data
        

        test_idx = list(range(test_start, test_end))
        train_idx = [i for i in range(self.len_data) if i not in test_idx]

        if data_mode == 'D0':
            if mode == "train":
                self.feature = np.asarray(self.data_original.iloc[train_idx, :-3]).astype(np.float32)
                self.label = np.asarray(self.data_original.iloc[train_idx, -1:]).astype(np.float32)
            elif mode == "test":
                self.feature = np.asarray(self.data_original.iloc[test_idx, :-3]).astype(np.float32)
                self.label = np.asarray(self.data_original.iloc[test_idx, -1:]).astype(np.float32)
        else:
            if mode == "train":
                self.feature = np.asarray(self.data_original.iloc[train_idx, 5:-10]).astype(np.float32)
                self.label = np.asarray(self.data_original.iloc[train_idx, -8:-7]).astype(np.float32)
            elif mode == "test":
                self.feature = np.asarray(self.data_original.iloc[test_idx, 5:-10]).astype(np.float32)
                self.label = np.asarray(self.data_original.iloc[test_idx, -8:-7]).astype(np.float32)
        
        if 'msc' in self.preprocess_methods:
            if mode == 'train':
                self.msc_ref = np.mean(self.feature, axis=0)
            else:
                if msc_ref is None:
                    raise ValueError("MSC requires reference spectrum in test mode")
                self.msc_ref = msc_ref
        
        if 'pca' in self.preprocess_methods:
            if mode == 'train':
                self.pca_model = PCA(n_components=pca_components)
                self.feature = self.pca_model.fit_transform(self.feature)
            else:
                if pca_model is None:
                    raise ValueError("PCA model required in test mode")
                self.feature = pca_model.transform(self.feature)
        
        self.sg_window = sg_window
        self.sg_polyorder = sg_polyorder
        self.wavelet = wavelet
        self.wavelet_level = wavelet_level
        self.wavelet_threshold = wavelet_threshold
        self.ma_window = ma_window
        self.als_lam = als_lam
        self.als_p = als_p
        self.als_niter = als_niter
        self.fourier_cutoff = fourier_cutoff
        
        self.real_len = len(self.feature)
        print(f'Loaded {self.real_len} {mode} samples (fold {fold_idx+1}/{n_folds}) with methods: {self.preprocess_methods}')

    def __getitem__(self, index):
        features = self.feature[index].copy()
        
        for method in self.preprocess_methods:
            if method == 'snv':
                features = self.snv_preprocess(features)
            elif method == 'sg':
                features = self.savgol_filter(features)
            elif method == 'msc':
                features = self.msc_correction(features)
            elif method == 'first':
                features = self.first_derivative(features)
            elif method == 'second':
                features = self.second_derivative(features)
            elif method == 'wavelet':
                features = self.wavelet_denoise(features)
            elif method == 'moving_average':
                features = self.moving_average(features)
            elif method == 'als':
                features = self.baseline_correct(features)
            elif method == 'fourier':
                features = self.fourier_denoise(features)
        
        if self.mode == "train":
            return torch.from_numpy(features).float(), torch.from_numpy(self.label[index]).float()
        else:
            return torch.from_numpy(features).float()

    def __len__(self):
        return self.real_len

    def snv_preprocess(self, x):
        mean = np.mean(x)
        std = np.std(x)
        if std == 0:
            std = 1
        return (x - mean) / std

    def savgol_filter(self, x):
        return savgol_filter(x, self.sg_window, self.sg_polyorder)

    def msc_correction(self, x):
        A = np.vstack([self.msc_ref, np.ones_like(self.msc_ref)]).T
        slope, intercept = np.linalg.lstsq(A, x, rcond=None)[0]
        return (x - intercept) / slope

    def first_derivative(self, x):
        return np.gradient(x)

    def second_derivative(self, x):
        return np.gradient(np.gradient(x))

    def wavelet_denoise(self, x):
        original_length = len(x)
        min_length = 2 ** (self.wavelet_level + 1)
        if original_length < min_length:
            padded_x = np.pad(x, (0, min_length - original_length), mode='constant')
        else:
            padded_x = x
        coeffs = pywt.wavedec(padded_x, self.wavelet, level=self.wavelet_level)
        coeffs[1:] = [pywt.threshold(c, self.wavelet_threshold, mode='soft') for c in coeffs[1:]]
        denoised_padded = pywt.waverec(coeffs, self.wavelet)
        denoised_x = denoised_padded[:original_length]
        return denoised_x

    def moving_average(self, x):
        return np.convolve(x, np.ones(self.ma_window)/self.ma_window, mode='same')
    def baseline_correct(self, x):
      
        L = len(x)
    
        D = diags([1, -2, 1], [0, 1, 2], shape=(L-2, L), format='csc')

        baseline_median = median_filter(x, size=101)  
        poly_coeff = Polynomial.fit(np.arange(L), baseline_median, deg=3).convert().coef
        baseline = np.polyval(poly_coeff[::-1], np.arange(L))  
    
        lambda_0 = self.als_lam                                
        
        for _ in range(self.als_niter):
            r = x - baseline      
            b = np.median(r) 
            w = 1 / (1 + (r - b) ** 2 / self.als_delta ** 2)#huber权重
            lambda_k = lambda_0 * np.exp(-self.als_alpha * np.std(r))
            W = diags(w, 0, shape=(L, L), format='csc')
            Z = W + lambda_k * D.T.dot(D)  #
            baseline = spsolve(Z, W.dot(x))
        p = np.polyfit(np.arange(L), baseline, 3)
        baseline_smooth = np.polyval(p, np.arange(L))
        return x - baseline_smooth
    # def baseline_correct(self, x): 
    #     L = len(x)
    #     D = diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
    #     w = np.ones(L)
    #     for _ in range(self.als_niter):
    #         W = diags(w, 0, shape=(L, L))
    #         Z = W + self.als_lam * D.dot(D.T)
    #         baseline = spsolve(Z, w * x)
    #         w = self.als_p * (x > baseline) + (1 - self.als_p) * (x < baseline)
    #     return x - baseline
    def fourier_denoise(self, x):
        fft = np.fft.fft(x)
        frequencies = np.fft.fftfreq(len(x))
        fft[np.abs(frequencies) > self.fourier_cutoff] = 0
        return np.fft.ifft(fft).real
