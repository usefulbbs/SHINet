import torch.autograd as autograd
from torch.autograd import Variable
import torch 
import torch.utils.data
from copy import deepcopy
import numpy as np
from models import UNet,Generator,Discriminator,pred_fc
from torch.optim.lr_scheduler import StepLR
from data_last_distance_fold import EnhancedSpectrumDataset
from model_symn import symlet
from torch.utils.data import DataLoader, ConcatDataset
import random
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import torch.nn as nn
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
def get_model(model):
    return deepcopy(model.state_dict())
def set_model_(model, state_dict):
    model.load_state_dict(deepcopy(state_dict))
    return model
def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    return model
def compute_gradient_penalty(D, real_samples, fake_samples, syn_label):
    alpha = torch.tensor(np.random.random((real_samples.size(0), 1)), dtype=torch.float32, device='cuda')
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates, syn_label)
    fake = torch.ones((real_samples.shape[0], 1), dtype=torch.float32, device='cuda', requires_grad=False)
    gradients = \
        autograd.grad(outputs=d_interpolates, inputs=interpolates, grad_outputs=fake, create_graph=True,
                      retain_graph=True,
                      only_inputs=True)[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2)
    return gradient_penalty
def ewc_loss(model, old_params, old_params_cov, lambda_ewc=1000):
    loss_ewc = 0
    for name, param in model.named_parameters():
        if name in old_params:  
            old_param = old_params[name]
            old_cov = old_params_cov[name]
            loss_ewc += (old_cov * (param - old_param).pow(2)).sum()
    return lambda_ewc * loss_ewc

def compute_fisher_information(model, dataloader, criterion):
    fisher_info = {}
    model.eval()  
    for name, param in model.named_parameters():
        fisher_info[name] = torch.zeros_like(param)
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)

        inputs = inputs.unsqueeze(1)
        inputs = torch.nn.functional.pad(inputs, (0, 3), "constant", 0)

        model.zero_grad()
        outputs = model(inputs)
        outputs=model.fc[0](outputs)
        loss = criterion(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None: 
                fisher_info[name] += param.grad ** 2
    for name in fisher_info:
        fisher_info[name] /= len(dataloader)
    return fisher_info
def compute_mmd(x, y, kernel='rbf'):
    def rbf_kernel(x, y, sigma=1.0):
        gamma = 1.0 / (2 * sigma ** 2)
        XX = torch.matmul(x, x.T)
        XY = torch.matmul(x, y.T)
        YY = torch.matmul(y, y.T)
        
        X_sqnorms = torch.diag(XX).unsqueeze(1)
        Y_sqnorms = torch.diag(YY).unsqueeze(1)

        K_xx = torch.exp(-gamma * (X_sqnorms - 2 * XX + X_sqnorms.T))
        K_xy = torch.exp(-gamma * (X_sqnorms - 2 * XY + Y_sqnorms.T))
        K_yy = torch.exp(-gamma * (Y_sqnorms - 2 * YY + Y_sqnorms.T))

        return K_xx, K_xy, K_yy

    K_xx, K_xy, K_yy = rbf_kernel(x, y)
    return K_xx.mean() - 2 * K_xy.mean() + K_yy.mean()

def compute_prototype_regression(model, data_loader, replay_type='moment', n_bins=20, n_quantiles=20, bandwidth=0.2, n_components=3):
    model.eval()
    embeddings_labels = []
    count = 0
    terminate_flag = min(len(data_loader), 200)

    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if i >= terminate_flag:
                break
            inputs, labels = data
            inputs = torch.autograd.Variable(inputs.cuda())
            inputs = inputs.unsqueeze(1)
            inputs = torch.nn.functional.pad(inputs, (0, 3), "constant", 0)
            outputs = model(inputs)
            embeddings_labels.extend(labels.cpu().numpy())

    embeddings_labels = np.asarray(embeddings_labels).flatten()

    prototype = {"replay_type": replay_type,
                 "total_labels_count": len(embeddings_labels)}
    if replay_type == 'moment':
        prototype['mean'] = np.mean(embeddings_labels)
        prototype['std'] = np.std(embeddings_labels)

    elif replay_type == 'quantile':
        prototype['quantiles'] = np.quantile(embeddings_labels, np.linspace(0, 1, n_quantiles + 1))

    elif replay_type == 'histogram':
        counts, bin_edges = np.histogram(embeddings_labels, bins=n_bins, density=True)
        probs = counts / counts.sum()
        prototype['bin_edges'] = bin_edges.tolist()
        prototype['probs'] = probs.tolist()

    elif replay_type == 'kde':
        kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(embeddings_labels.reshape(-1, 1))
        prototype['kde_model'] = kde

    elif replay_type == 'gmm':
        gmm = GaussianMixture(n_components=n_components).fit(embeddings_labels.reshape(-1, 1))
        prototype['gmm_model'] = gmm
    else:
        raise ValueError(f"Unknown replay_type {replay_type}")

    return prototype
def replay_labels_from_prototype(prototype, n_samples):
    replay_type = prototype['replay_type']
    max_samples = prototype.get('total_labels_count', None)
    if max_samples is not None and n_samples > max_samples:
        n_samples = max_samples

    if replay_type == 'moment':
        mean, std = prototype['mean'], prototype['std']
        replay = np.random.normal(loc=mean, scale=std, size=n_samples)

    elif replay_type == 'quantile':
        quantiles = np.array(prototype['quantiles'])
        counts = np.ones(len(quantiles) - 1)  
        replay = []
        for i in range(len(counts)):
            count = int(n_samples / len(counts))
            sample = np.random.uniform(quantiles[i], quantiles[i + 1], count)
            replay.extend(sample)
        replay = np.array(replay[:n_samples])

    elif replay_type == 'histogram':
        bin_edges = np.array(prototype['bin_edges'])
        probs = np.array(prototype['probs'])
        bin_indices = np.random.choice(len(probs), size=n_samples, p=probs / probs.sum())
        replay = np.random.uniform(bin_edges[bin_indices], bin_edges[bin_indices + 1])

    elif replay_type == 'kde':
        kde = prototype['kde_model']
        replay = kde.sample(n_samples).flatten()


    elif replay_type == 'gmm':
        gmm = prototype['gmm_model']
        replay = gmm.sample(n_samples)[0].flatten()
    else:
        raise ValueError(f"Unknown replay_type {replay_type}")

    return replay
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
def compute_regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = torch.sqrt(torch.tensor(mse)).item()
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2

def train_task(train_loader,fold,prototype={},replay_mode='kde',current_task=0,num_task=0):
    if current_task==0:
        # model=UNet(1,1,16)
        model=symlet(1,1,16)
    else:
        model=torch.load(os.path.join(save_path,"task{}_{}.pth".format(current_task-1,fold)),weights_only=False)
        model_old=deepcopy(model)
        model_old.eval()
        model_old=freeze_model(model_old)
    model.to(device)
    if current_task==0:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0002)
        scheduler = StepLR(optimizer, step_size=40, gamma=0.8) 
    elif current_task==1:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0002)
        scheduler = StepLR(optimizer, step_size=50, gamma=0.8)
    elif current_task==2:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0002)
        scheduler = StepLR(optimizer, step_size=60, gamma=0.8)
        
    loss_mse = torch.nn.MSELoss(reduction='sum')
    lambda_gp =10.0
    lambda_lwf = 0.001
    if current_task==0:
        generator = Generator(feat_dim=128,latent_dim=128, hidden_dim=128, class_dim=1)
        discriminator = Discriminator(model,feat_dim=128,hidden_dim=128, class_dim=1)
    else:
        generator=torch.load(os.path.join(save_path,"generator_task{}_{}.pth".format(current_task-1,fold)), weights_only=False)
        discriminator=torch.load(os.path.join(save_path,"discriminator_task{}_{}.pth".format(current_task-1,fold)), weights_only=False)
        generator_old=deepcopy(generator)
        generator_old.eval()
        generator_old=freeze_model(generator_old)

    generator.to(device)
    discriminator.to(device)
    if current_task==0:
        optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0005, betas=(0.5, 0.999))
        optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        scheduler_G = StepLR(optimizer_G, step_size=30, gamma=0.5)
        scheduler_D = StepLR(optimizer_D, step_size=30, gamma=0.5)

    elif current_task>0:
        optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0005, betas=(0.5, 0.999))
        optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        scheduler_G = StepLR(optimizer_G, step_size=30, gamma=0.5)
        scheduler_D = StepLR(optimizer_D, step_size=30, gamma=0.5)
    for p in generator.parameters(): 
        p.requires_grad = False
    num_epochs=150 
    best_loss = float('inf')                                                                                                                 
    for epoch in range(num_epochs):
        if current_task>0:
            model=model.eval()
        else:
            model=model.train()
        train_loss=0
        gan_dic=[]
        replay_dic=[]
        pre_dic=[]
        true_dic=[]
        if current_task>0:
            min_value, max_value = 8.0, 30.0
            total_labels_count = prototype.get('total_labels_count')
            replay_labels_all = replay_labels_from_prototype(prototype, n_samples=total_labels_count)
            replay_labels_all = np.clip(replay_labels_all, min_value, max_value)
            replay_labels_all = torch.from_numpy(replay_labels_all).to(device).float().unsqueeze(1)
        for i,data in enumerate(train_loader,0):
            features,labels=data
            features,labels=features.to(device),labels.to(device)
            features=features.unsqueeze(1)
            features=torch.nn.functional.pad(features, (0, 3), "constant", 0)
            loss = torch.zeros(1).cuda()
            loss_aug = torch.zeros(1).cuda()
            optimizer.zero_grad()
            embed_feat=model(features)
            loss_fn=torch.nn.L1Loss()
            if current_task==0:
                soft_pred_label_1=model.fc[0](embed_feat)
                soft_pred_label=torch.stack([soft_pred_label_1],dim=-1)
                soft_pred_label=soft_pred_label.squeeze(1)
                loss=loss_fn(soft_pred_label,labels)
            else:
                embed_feat_old=model_old(features) 
                old_outputs=model_old.fc[0](embed_feat_old)
                new_outputs=model.fc[0](embed_feat)
                soft_targets = torch.softmax(old_outputs / 2.0, dim=1)
                soft_predictions = torch.log_softmax(new_outputs /  2.0, dim=1)
                distillation_loss = nn.KLDivLoss(reduction='batchmean')
                distill_loss = distillation_loss(soft_predictions, soft_targets) * (2.0 ** 2)
            if current_task>0:

                loss_aug=torch.dist(embed_feat,embed_feat_old,2)
                loss +=loss_aug*0.5

            if current_task>0:
                replay_cursor = 0
                batch_size = embed_feat.size(0)
                end_idx = replay_cursor + batch_size
                if end_idx <= total_labels_count:
                    embed_sythesis_labels = replay_labels_all[replay_cursor:end_idx]
                    z = torch.randn(embed_sythesis_labels.size(0), 128).to(device)
                    embed_sythesis = generator(z, embed_sythesis_labels)
                else:
                    embed_sythesis_labels = replay_labels_all[replay_cursor:total_labels_count]
                    z = torch.randn(embed_sythesis_labels.size(0), 128).to(device)
                    embed_sythesis = generator(z, embed_sythesis_labels)

                replay_cursor = (replay_cursor + batch_size) % total_labels_count

                embed_label=model.fc[0](embed_sythesis)
                loss_1=loss_fn(embed_label,embed_sythesis_labels)
                new_feature=torch.cat((embed_feat,embed_sythesis),dim=0)
                new_label=torch.cat((labels,embed_sythesis_labels),dim=0)
                pred_label_1=model.fc[0](new_feature)
         
                pred_label=torch.stack([pred_label_1],dim=-1)
                pred_label=pred_label.squeeze(1)
                old_params = torch.load(os.path.join(save_path,"model_params{}_{}.pth".format(current_task-1,fold)), weights_only=False)
                old_params_cov=torch.load(os.path.join(save_path,'fisher_info_task_{}_{}.pth'.format(current_task-1,fold)), weights_only=False)
                ewc_loss_value = ewc_loss(model, old_params, old_params_cov)
                loss=loss_fn(pred_label,new_label)+ewc_loss_value+ (1 - 0.5) * distill_loss
                if epoch==num_epochs-1:
                    gan_dic = np.concatenate([gan_dic, embed_label.detach().cpu().numpy().squeeze(1)])
                    replay_dic = np.concatenate([replay_dic, embed_sythesis_labels.detach().cpu().numpy().squeeze(1)])
                    pre_dic = np.concatenate([pre_dic, pred_label.detach().cpu().numpy().squeeze(1)])
                    true_dic = np.concatenate([true_dic, new_label.detach().cpu().numpy().squeeze(1)])        
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss+=loss.item()
        train_loss /=len(train_loader)
        gan_dic = np.array(gan_dic)  
        replay_dic = np.array(replay_dic)
        pre_dic = np.array(pre_dic)  
        true_dic = np.array(true_dic)
        if (epoch+1)%10==0:
            logger.info(f'Epoch[{epoch+1}/{num_epochs}],Loss:{train_loss:.4f}')
        if (epoch+1)==num_epochs:
            if current_task>0:
                gan_r2=compute_regression_metrics(replay_dic,gan_dic)
                true_r2=compute_regression_metrics(true_dic,pre_dic)
                logger.info(f"gan_r2: {gan_r2}\ntrue_r2: {true_r2}") 
            torch.save(model,os.path.join(save_path,"task{}_{}.pth".format(current_task,fold)))
            old_params = {name: param.clone() for name, param in model.named_parameters()}
            torch.save(old_params,os.path.join(save_path,"model_params{}_{}.pth".format(current_task,fold)))
            fisher_info_task_1 = compute_fisher_information(model, train_loader, loss_fn)
            torch.save(fisher_info_task_1, os.path.join(save_path,'fisher_info_task_{}_{}.pth'.format(current_task,fold)))

    if current_task>0:
        model=model.eval()
    for p in model.parameters(): 
        p.requires_grad = False
    for p in generator.parameters():  
        p.requires_grad = True
    criterion_pred=torch.nn.L1Loss().cuda()
    if current_task !=num_task:
        label_dic=[]
        fake_dic=[]
        gan_epochs=200
        best_g_loss=float('inf') 
        for epoch in range(gan_epochs):
            loss_log={'D/loss': 0.0,'G/loss': 0.0}
            for i,data in enumerate(train_loader,0):
                for p in discriminator.parameters():
                    p.requires_grad = True
                features,labels=data
                features,labels=features.to(device),labels.to(device)
                features=features.unsqueeze(1)
                features=torch.nn.functional.pad(features, (0, 3), "constant", 0)
                optimizer_D.zero_grad()
                real_feat=model(features)
                z = torch.Tensor(np.random.normal(0, 1, (labels.size(0), 128))).to(device)
                syn_label=labels
                fake_feat=generator(z,syn_label)
                fake_validity= discriminator(fake_feat, syn_label)
                real_validity = discriminator(real_feat, syn_label)
                fake_feat_label=model.fc[0](fake_feat)
                disc_real_acgan=model.fc[0](real_feat)


                d_loss_rf = -torch.mean(real_validity) + torch.mean(fake_validity)
                gradient_penalty = compute_gradient_penalty(discriminator, real_feat, fake_feat, syn_label).mean()
                d_loss_fake=criterion_pred(fake_feat_label,syn_label)
                d_loss_lbls = criterion_pred(disc_real_acgan, syn_label)
                d_loss =lambda_gp * gradient_penalty+d_loss_lbls+d_loss_fake
                d_loss.backward()
                optimizer_D.step()
                scheduler_D.step()
                loss_log['D/loss'] += d_loss.item()
                del d_loss_rf
                if i % 5 == 0:
                    for p in discriminator.parameters():
                        p.requires_grad = False
                    optimizer_G.zero_grad()
                    z = torch.zeros((labels.size(0), 128)).to(device)
                    fake_feat = generator(z, syn_label)
                    fake_validity = discriminator(fake_feat, syn_label)
                    disc_fake_acgan=model.fc[0](fake_feat)
                    if current_task>0:
                        embed_label_sythesis = []
                        random_perm = list(range(3))
                        pre_index=random_perm
                        for _ in range(labels.size(0)):
                            np.random.shuffle(random_perm)
                            selected_label = [pre_index[i] for i in random_perm[:1]]
                            embed_label_sythesis.append(selected_label)
                        embed_label_sythesis = np.asarray(embed_label_sythesis)
                        embed_label_sythesis = torch.from_numpy(embed_label_sythesis)
                        syn_label_pre=embed_label_sythesis.to(device)
                        pre_feat = generator(z, syn_label_pre) 
                        pre_feat_old = generator_old(z, syn_label_pre)
                        loss_aug = loss_mse(pre_feat, pre_feat_old)
                    g_loss_rf = -torch.mean(fake_validity)
                    mmd_loss = compute_mmd(real_feat.detach(), fake_feat)
                    g_loss_lbls = criterion_pred(disc_fake_acgan, labels)
                    if epoch==gan_epochs-1:
                        label_dic = np.concatenate([label_dic, labels.detach().cpu().numpy().squeeze(1)])
                        fake_dic = np.concatenate([fake_dic, disc_fake_acgan.detach().cpu().numpy().squeeze(1)])
                    g_loss=g_loss_lbls+ 0.5*mmd_loss+g_loss_rf 
                    loss_log['G/loss'] += g_loss.item()
                    del g_loss_rf
                    g_loss.backward()
                    optimizer_G.step()
                    scheduler_G.step()
            label_dic = np.array(label_dic) 
            fake_dic = np.array(fake_dic)
            if (epoch+1)%20==0:
                logger.info('[GAN Epoch %05d]\t D Loss: %.3f \t G Loss: %.3f ' % (
                epoch + 1, loss_log['D/loss'], loss_log['G/loss']))
            if epoch==gan_epochs-1:
                r2=compute_regression_metrics(label_dic,fake_dic)
                logger.info(r2)
                torch.save(generator,os.path.join(save_path,"generator_task{}_{}.pth".format(current_task,fold)))
                torch.save(discriminator,os.path.join(save_path,"discriminator_task{}_{}.pth".format(current_task,fold)))
                
    prototype=compute_prototype_regression(model, train_loader, replay_type=replay_mode)
    return prototype
def compute_regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mae, r2

def evaluate_model(model, dataloader, true_labels, dataset_name=""):
    model.eval()
    pred_labels = []
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device).to(torch.float32)
            data = data.unsqueeze(1)
            data = torch.nn.functional.pad(data, (0, 3), "constant", 0)
            outputs = model(data)
            out1 = model.fc[0](outputs)
            outputs = torch.stack([out1], dim=-1)
            outputs = outputs.squeeze(1)
            pred_labels.extend(outputs.cpu().numpy())
    
    pred_labels = np.array(pred_labels)
    mse, rmse, mae, r2 = compute_regression_metrics(true_labels[:, 0], pred_labels[:, 0])
    
    if dataset_name:
        logger.info(f"\n=== Results on {dataset_name} ===")
    logger.info(f'MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}')
    
    return pred_labels,{"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}
if __name__=="__main__":
    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    seed_everything(41)
current_task=0
n_folds = 5
all_fold_results = {
    "D0_task0": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D0_task1": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D0_task2": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D1_task1": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D1_task2": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D2_task2": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "Combined_task2": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D1_task0": {"mse": [], "rmse": [], "mae": [], "r2": []},
    "D2_task0": {"mse": [], "rmse": [], "mae": [], "r2": []},
}


for fold_idx in range(n_folds):
    save_path='the_last/last/model_last_fold/{}'.format(fold_idx)
    os.makedirs(save_path, exist_ok=True)
    import logging
    os.makedirs('the_last/last/model_last_fold/', exist_ok=True)
    logger = logging.getLogger("train_logger")
    if logger.hasHandlers():
        logger.handlers.clear() 
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(os.path.join('the_last/last/model_last_fold', "train.log"))
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.info(f"\n=== Fold {fold_idx+1}/{n_folds} ===")
    procress=['snv','first','sg']
    replay_mode='kde'
    for current_task in range(3):
        logger.info(f"\nTraining task {current_task}")
        if current_task == 0:
            prototype={}
            D0_path = "learning/data/average_5mm2.csv"
            train_dataset = EnhancedSpectrumDataset(
                D0_path,
                data_mode='D0',
                mode="train",
                fold_idx=fold_idx,
                n_folds=n_folds,
                preprocess_methods=procress,
                sg_window=5,
                sg_polyorder=2,
                als_lam=1e5,
                pca_components=10
            )
            train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
            prototype = train_task(train_loader,fold=fold_idx, prototype=prototype,replay_mode=replay_mode, current_task=current_task,num_task=2)
            torch.save(prototype,os.path.join(save_path,"prototype{}_{}.pth".format(current_task,fold_idx)))
            test_dataset_0 = EnhancedSpectrumDataset(
                D0_path, data_mode='D0', mode="test",
                preprocess_methods=procress,
                sg_window=5, sg_polyorder=2, als_lam=1e5, pca_components=10
            )
            test_loader_0 = DataLoader(test_dataset_0, batch_size=32, shuffle=False)
        elif current_task == 1:
            prototype=torch.load(os.path.join(save_path,"prototype{}_{}.pth".format(current_task-1,fold_idx)), weights_only=False)
            D1_path = "learning/data/true_data_s2_15.csv"
            train_dataset = EnhancedSpectrumDataset(
                D1_path,
                data_mode='D1',
                mode="train",
                fold_idx=fold_idx,
                n_folds=n_folds,
                preprocess_methods=procress,
                sg_window=5,
                sg_polyorder=2,
                als_lam=1e5,
                pca_components=10
            )
            train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
            prototype = train_task( train_loader, fold=fold_idx, prototype=prototype,replay_mode=replay_mode, current_task=current_task,num_task=2)
            torch.save(prototype,os.path.join(save_path,"prototype{}_{}.pth".format(current_task,fold_idx)))
            test_dataset_1 = EnhancedSpectrumDataset(
                D1_path, data_mode='D1', mode="test",
                preprocess_methods=procress,
                sg_window=5, sg_polyorder=2, als_lam=1e5, pca_components=10
            )  
            test_loader_1 = DataLoader(test_dataset_1, batch_size=32, shuffle=False)
        elif current_task == 2:
            prototype=torch.load(os.path.join(save_path,"prototype{}_{}.pth".format(current_task-1,fold_idx)), weights_only=False)
            D2_path = "learning/data/true_data_s2_25.csv"
            train_dataset = EnhancedSpectrumDataset(
                D2_path,
                data_mode='D2',
                mode="train",
                fold_idx=fold_idx,
                n_folds=n_folds,
                preprocess_methods=procress,
                sg_window=5,
                sg_polyorder=2,
                als_lam=1e5,
                pca_components=10
            )
            train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
            prototype = train_task(train_loader, fold=fold_idx, prototype=prototype,replay_mode=replay_mode, current_task=current_task,num_task=2)
            torch.save(prototype,os.path.join(save_path,"prototype{}_{}.pth".format(current_task,fold_idx)))
            test_dataset_2 = EnhancedSpectrumDataset(
                D2_path, data_mode='D2', mode="test",
                preprocess_methods=procress,
                sg_window=5, sg_polyorder=2, als_lam=1e5, pca_components=10
            )
            test_loader_2 = DataLoader(test_dataset_2, batch_size=32, shuffle=False)
            all_test_dataset = ConcatDataset([test_dataset_0, test_dataset_1, test_dataset_2])
            all_test_loader = DataLoader(all_test_dataset, batch_size=135, shuffle=False)

            label_0 = test_dataset_0.label
            label_1 = test_dataset_1.label
            label_2 = test_dataset_2.label
            all_labels = np.concatenate((label_0, label_1, label_2), axis=0)
        current_task += 1
    logger.info(prototype)
    model_task0 = torch.load(os.path.join(save_path, 'task0_{}.pth'.format(fold_idx)), 
                        map_location=device, 
                        weights_only=False)
    model_task1 = torch.load(os.path.join(save_path, 'task1_{}.pth'.format(fold_idx)), 
                                    map_location=device, 
                                    weights_only=False)
    model_task2 = torch.load(os.path.join(save_path, 'task2_{}.pth'.format(fold_idx)), 
                                    map_location=device, 
                                    weights_only=False)
    logger.info("\n==== Testing D0 Dataset ====")
    logger.info("Using Task0 Model:")
    _,pred_0_task0 = evaluate_model(model_task0, test_loader_0, label_0)
    logger.info("\nUsing Task1 Model:")
    _,pred_0_task1 = evaluate_model(model_task1, test_loader_0, label_0)
    logger.info("\nUsing Task2 Model:")
    _,pred_0_task2 = evaluate_model(model_task2, test_loader_0, label_0)

    logger.info("\n==== Testing D1 Dataset ====")
    logger.info("Using Task0 Model:")
    _,pred_1_task0 = evaluate_model(model_task0, test_loader_1, label_1)
    logger.info("Using Task1 Model:")
    _,pred_1_task1 = evaluate_model(model_task1, test_loader_1, label_1)
    logger.info("\nUsing Task2 Model:")
    _,pred_1_task2 = evaluate_model(model_task2, test_loader_1, label_1)

    logger.info("\n==== Testing D2 Dataset ====")
    logger.info("Using Task0 Model:")
    _,pred_2_task0 = evaluate_model(model_task0, test_loader_2, label_2)
    logger.info("Using Task2 Model:")
    _,pred_2_task2 = evaluate_model(model_task2, test_loader_2, label_2)

    logger.info("\n==== Testing Combined Dataset with Task2 Model ====")
    all_pred_labels,all_pred_task2 = evaluate_model(model_task2, all_test_loader, all_labels, "Combined Dataset")

    for metric in ["mse", "rmse", "mae", "r2"]:
        all_fold_results["D0_task0"][metric].append(pred_0_task0[metric])
        all_fold_results["D0_task1"][metric].append(pred_0_task1[metric])
        all_fold_results["D0_task2"][metric].append(pred_0_task2[metric])
        all_fold_results["D1_task1"][metric].append(pred_1_task1[metric])
        all_fold_results["D1_task2"][metric].append(pred_1_task2[metric])
        all_fold_results["D2_task2"][metric].append(pred_2_task2[metric])
        all_fold_results["Combined_task2"][metric].append(all_pred_task2[metric])
        all_fold_results["D1_task0"][metric].append(pred_1_task0[metric])
        all_fold_results["D2_task0"][metric].append(pred_2_task0[metric])

logger.info("\n===== Final Cross-Validation Summary =====\n")
for task_name, metrics in all_fold_results.items():
    logger.info(f"\n>>> {task_name} <<<")
    for metric_name, values in metrics.items():
        mean = np.mean(values)
        std = np.std(values)
        logger.info(f"{metric_name.upper()} - Mean: {mean:.4f}, Std: {std:.4f}")

      




