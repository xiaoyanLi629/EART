from loss import EmbodiedLoss
import torch
import torch.nn.functional as F

def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, total_epochs, pbar=None, model_type='basic'):
    model.train()
    total_loss = 0
    total_xy_loss = 0
    total_wh_loss = 0
    total_obj_loss = 0
    total_noobj_loss = 0
    
    # 具身智能模型的额外损失项
    total_uncertainty_loss = 0
    total_action_loss = 0
    total_attention_loss = 0
    
    # IIET模型的额外损失项
    total_identity_loss = 0
    total_counterfactual_loss = 0
    total_adversarial_loss = 0
    
    # Faster R-CNN模型的损失
    total_rpn_loss = 0
    total_roi_loss = 0
    
    batch_memory_states = None  # 用于具身智能模型
    
    for batch_idx, batch in enumerate(train_loader):
        # 获取数据
        images = batch['image'].to(device)
        targets = batch['boxes'].to(device)
        
        # 前向传播 (根据模型类型)
        if model_type in ['basic', 'yolov11', 'rtdetr', 'nanodet', 'yolov7']:
            # 这些模型使用相同的输入格式
            predictions = model(images)

            # 添加这些行，计算损失
            loss, loss_components = criterion(predictions, targets)
            
            # 记录损失组件
            xy_loss, wh_loss, obj_loss, noobj_loss = loss_components
            total_xy_loss += xy_loss
            total_wh_loss += wh_loss
            total_obj_loss += obj_loss
            total_noobj_loss += noobj_loss
        elif model_type == 'fasterrcnn':
            # Faster R-CNN模型使用不同的训练方式
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            loss_value = losses.item()
            
            # 分解损失
            total_loss += loss_value
            if 'loss_objectness' in loss_dict:
                total_rpn_loss += loss_dict['loss_objectness'].item()
            if 'loss_rpn_box_reg' in loss_dict:
                total_rpn_loss += loss_dict['loss_rpn_box_reg'].item()
            if 'loss_classifier' in loss_dict:
                total_roi_loss += loss_dict['loss_classifier'].item()
            if 'loss_box_reg' in loss_dict:
                total_roi_loss += loss_dict['loss_box_reg'].item()
            
            # 更新总进度条
            if pbar is not None:
                pbar.set_postfix(epoch=f"{epoch+1}/{total_epochs}", loss=loss_value)
                pbar.update(1)
            
            # 反向传播和优化
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            # 跳过此批次的其余部分，因为Faster R-CNN的处理方式不同
            continue
        elif model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
            # 具身智能模型需要元数据
            # 模拟元数据（实际应用中应来自传感器）
            # metadata = torch.randn(images.shape[0], 32, device=device)
            metadata = torch.zeros(images.shape[0], 32, device=device)
            
            # 前向传播 (根据是否使用时空记忆)
            if hasattr(model, 'use_memory') and model.use_memory and batch_memory_states is not None:
                # 对IIET和EART模型，添加training=True标志
                if model_type in ['embodied_iiet', 'embodied_eart']:
                    output_dict = model(images, metadata, batch_memory_states, targets = targets, training=True)
                else:
                    output_dict = model(images, metadata, batch_memory_states, targets = targets)
            else:
                # 对IIET和EART模型，添加training=True标志
                if model_type in ['embodied_iiet', 'embodied_eart']:
                    output_dict = model(images, metadata, targets = targets, training=True)
                else:
                    output_dict = model(images, metadata, targets = targets)
            
            # 获取预测结果
            predictions = output_dict
            
            # 获取记忆状态 (如果有)
            if hasattr(model, 'use_memory') and model.use_memory and 'memory_state' in output_dict:
                batch_memory_states = output_dict['memory_state']
                
                # 为了避免记忆泄漏，每隔几个批次重置记忆
                if batch_idx % 10 == 0:
                    batch_memory_states = None
            
            # 计算具身智能模型的复合损失
            # 检查criterion是否为EmbodiedLoss类型
            if model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart'] and isinstance(criterion, EmbodiedLoss):
                # 具身智能模型损失函数需要metadata参数
                loss, loss_components = criterion(predictions, targets, metadata)
            else:
                # 基础检测模型损失函数只需要predictions和targets
                loss, loss_components = criterion(predictions, targets)
            
            # 记录损失组件
            xy_loss, wh_loss, obj_loss, noobj_loss = loss_components
            total_xy_loss += xy_loss
            total_wh_loss += wh_loss
            total_obj_loss += obj_loss
            total_noobj_loss += noobj_loss
            
            # 针对IIET模型的额外损失计算
            if model_type in ['embodied_iiet', 'embodied_eart'] and 'z_mean' in predictions and 'z_logvar' in predictions:
                # VAE KL散度损失
                mu = predictions['z_mean']
                logvar = predictions['z_logvar']
                # 确保mu和logvar是一维或二维张量
                if mu.dim() > 2:
                    mu = mu.view(mu.size(0), -1)
                if logvar.dim() > 2:
                    logvar = logvar.view(logvar.size(0), -1)
                # KL散度计算
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) * 0.001
                # loss = loss + kl_loss
                
                # 反事实真实性损失（如果有）
                if 'counterfactual_realism' in predictions:
                    cf_realism = predictions['counterfactual_realism']
                    real_labels = torch.ones_like(cf_realism, device=device)
                    cf_loss = F.binary_cross_entropy(cf_realism, real_labels) * 0.01
                    # loss = loss + cf_loss
                    total_counterfactual_loss += cf_loss.item()
                
                # 身份对抗损失（如果有）
                if 'detector_logits' in predictions and 'concealer_logits' in predictions:
                    detector_logits = predictions['detector_logits']
                    concealer_logits = predictions['concealer_logits']
                    
                    # 目标是最大化两种身份之间的差异
                    id_loss = -torch.mean(torch.abs(detector_logits - concealer_logits)) * 0.01
                    # loss = loss + id_loss
                    total_identity_loss += id_loss.item()
                    
            # EART模型的额外损失计算
            if model_type in ['embodied_eart']:
                # 元认知一致性损失（如果有）
                if 'identity_conflict' in predictions and predictions['identity_conflict'] is not None:
                    # 鼓励适当的冲突检测（0.5为理想中点）
                    conflict = predictions['identity_conflict']
                    conflict_loss = torch.mean((conflict - 0.5).pow(2)) * 0.01
                    # loss = loss + conflict_loss
                    
                # 适宜性损失（如果有）
                if 'suitability_map' in predictions and 'cultivation_proposals' in predictions:
                    suitability_map = predictions['suitability_map']
                    proposals = predictions['cultivation_proposals']
                    
                    if suitability_map is not None and proposals is not None and torch.any(proposals.sum(dim=-1) > 0):
                        # 环境适宜性损失 - 鼓励提案区域的适宜性高
                        batch_size, max_det, _ = proposals.shape
                        valid_proposals = torch.any(proposals.sum(dim=-1) > 0, dim=1)
                        
                        if torch.any(valid_proposals):
                            # 计算提案位置的适宜性得分
                            suitability_loss = torch.tensor(0.0, device=device)
                            
                            valid_batch_indices = torch.where(valid_proposals)[0]
                            for idx in valid_batch_indices:
                                # 获取有效提案
                                valid_idx = torch.where(proposals[idx].sum(dim=-1) > 0)[0]
                                for prop_idx in valid_idx:
                                    # 获取提案坐标
                                    x, y, w, h, conf = proposals[idx, prop_idx]
                                    
                                    # 转换为网格坐标
                                    map_h, map_w = suitability_map.shape[-2:]
                                    grid_x = int(x.item() * map_w)
                                    grid_y = int(y.item() * map_h)
                                    
                                    # 边界检查
                                    grid_x = min(max(0, grid_x), map_w-1)
                                    grid_y = min(max(0, grid_y), map_h-1)
                                    
                                    # 获取位置的适宜性
                                    suitability = suitability_map[idx, 0, grid_y, grid_x]
                                    
                                    # 添加到损失（鼓励高适宜性）
                                    suitability_loss = suitability_loss - conf * suitability
                            
                            # 加权并添加到总损失
                            if valid_batch_indices.shape[0] > 0:
                                suitability_loss = suitability_loss / valid_batch_indices.shape[0] * 0.1
                                # loss = loss + suitability_loss
            
            # 具身智能模型的额外损失组件
            if 'uncertainty_loss' in loss_components:
                total_uncertainty_loss += loss_components['uncertainty_loss']
            if 'action_loss' in loss_components:
                total_action_loss += loss_components['action_loss']
            if 'attention_loss' in loss_components:
                total_attention_loss += loss_components['attention_loss']
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 记录总损失
        total_loss += loss.item()
        
        # 更新总进度条
        if pbar is not None:
            pbar.set_postfix(epoch=f"{epoch+1}/{total_epochs}", loss=loss.item())
            pbar.update(1)
        
        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 计算平均损失
    avg_loss = total_loss / len(train_loader)
    avg_xy_loss = total_xy_loss / len(train_loader)
    avg_wh_loss = total_wh_loss / len(train_loader)
    avg_obj_loss = total_obj_loss / len(train_loader)
    avg_noobj_loss = total_noobj_loss / len(train_loader)
    
    # 构建损失组件字典
    loss_components = {
        'xy_loss': avg_xy_loss,
        'wh_loss': avg_wh_loss,
        'obj_loss': avg_obj_loss,
        'noobj_loss': avg_noobj_loss
    }
    
    # 具身智能模型额外损失组件
    if model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
        avg_uncertainty_loss = total_uncertainty_loss / len(train_loader) if total_uncertainty_loss > 0 else 0
        avg_action_loss = total_action_loss / len(train_loader) if total_action_loss > 0 else 0
        avg_attention_loss = total_attention_loss / len(train_loader) if total_attention_loss > 0 else 0
        
        loss_components.update({
            'uncertainty_loss': avg_uncertainty_loss,
            'action_loss': avg_action_loss,
            'attention_loss': avg_attention_loss
        })
    
    # IIET特有的损失组件
    if model_type in ['embodied_iiet', 'embodied_eart']:
        avg_identity_loss = total_identity_loss / len(train_loader) if total_identity_loss > 0 else 0
        avg_counterfactual_loss = total_counterfactual_loss / len(train_loader) if total_counterfactual_loss > 0 else 0
        avg_adversarial_loss = total_adversarial_loss / len(train_loader) if total_adversarial_loss > 0 else 0
        
        loss_components.update({
            'identity_loss': avg_identity_loss,
            'counterfactual_loss': avg_counterfactual_loss,
            'adversarial_loss': avg_adversarial_loss
        })
        
        # EART特有的额外损失组件
        if model_type == 'embodied_eart':
            # 这里可以添加特定于EART的损失组件
            pass
    
    # Faster R-CNN特有的损失组件
    if model_type == 'fasterrcnn':
        avg_rpn_loss = total_rpn_loss / len(train_loader) if total_rpn_loss > 0 else 0
        avg_roi_loss = total_roi_loss / len(train_loader) if total_roi_loss > 0 else 0
        
        loss_components.update({
            'rpn_loss': avg_rpn_loss,
            'roi_loss': avg_roi_loss
        })
    
    return avg_loss, loss_components