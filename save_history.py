import os
from validate import validate
from save_metrics import save_metrics
from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss
)

def save_train_history(model, train_loader, val_loader, device, epoch, output_dir, val_maps, train_maps, best_map, args, optimizer, logger):
    logger.debug(f"在验证集上评估模型 (轮次 {epoch+1})...")
    metrics = validate(model, val_loader, device, epoch, output_dir, model_type=args.model_type, iou_threshold=args.iou_threshold, confidence_threshold=args.confidence_threshold, generate_heatmap=args.generate_heatmap)
    val_map = metrics['mAP']
    val_maps.append(val_map)
    
    logger.debug(f"验证 mAP: {val_map:.4f}, "
                f"Precision: {metrics['precision']:.4f}, "
                f"Recall: {metrics['recall']:.4f}, "
                f"推理时间: {metrics['inference_time']:.2f}ms/图")
    
    # 保存验证指标到CSV
    val_metrics = {
        'epoch': epoch + 1,
        'mAP': val_map,
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1_score'],
        'inference_time': metrics['inference_time']
    }
    save_metrics(output_dir, val_metrics, 'val_metrics.csv', verbose=False)
    
    # 保存最佳模型
    if val_map > best_map:
        best_map = val_map
        save_checkpoint(
            model, optimizer, epoch, val_map, best_map,
            os.path.join(output_dir, 'checkpoints', 'best_model.pth')
        )
        logger.debug(f"保存新的最佳模型 (mAP: {val_map:.4f})")

    logger.debug(f"在训练集上评估模型 (轮次 {epoch+1})...")
    metrics_train = validate(model, train_loader, device, epoch, output_dir, model_type=args.model_type, iou_threshold=args.iou_threshold, confidence_threshold=args.confidence_threshold)
    train_map = metrics_train['mAP']
    train_maps.append(train_map)
    
    logger.debug(f"验证 mAP: {train_map:.4f}, "
                f"Precision: {metrics_train['precision']:.4f}, "
                f"Recall: {metrics_train['recall']:.4f}, "
                f"推理时间: {metrics_train['inference_time']:.2f}ms/图")
    
    # 保存验证指标到CSV
    metrics_train = {
        'epoch': epoch + 1,
        'mAP': train_map,
        'precision': metrics_train['precision'],
        'recall': metrics_train['recall'],
        'f1_score': metrics_train['f1_score'],
        'inference_time': metrics_train['inference_time']
    }
    save_metrics(output_dir, metrics_train, 'train_metrics.csv', verbose=False)

def save_test_history(model, test_loader, device, epoch, output_dir, val_maps, train_maps, best_map, args, timestamp, logger):
    logger.debug("在测试集上评估模型并生成热力图...")
    # 在测试阶段生成热力图
    metrics = validate(
        model, 
        test_loader, 
        device, 
        args.epochs, 
        output_dir, 
        model_type=args.model_type, 
        iou_threshold=args.iou_threshold, 
        confidence_threshold=args.confidence_threshold,
        generate_heatmap=args.generate_heatmap  # 生成热力图
    )
    logger.debug(f"测试 mAP: {metrics['mAP']:.4f}, "
              f"Precision: {metrics['precision']:.4f}, "
              f"Recall: {metrics['recall']:.4f}, "
              f"F1: {metrics['f1_score']:.4f}, "
              f"推理时间: {metrics['inference_time']:.2f}ms/图")
    
    # 保存最终测试指标到CSV
    test_metrics = {
        'mAP': metrics['mAP'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1_score'],
        'inference_time': metrics['inference_time']
    }
    save_metrics(output_dir, test_metrics, 'test_metrics.csv', verbose=False)
    
    # 将最终结果保存到单独的文件中以便快速查看
    with open(os.path.join(output_dir, 'final_results.txt'), 'w') as f:
        f.write(f"模型: {args.model_type}_{args.model_size}\n")
        f.write(f"数据集: {os.path.basename(args.data_dir)}\n")
        f.write(f"时间戳: {timestamp}\n\n")
        f.write(f"最佳验证 mAP: {best_map:.4f}\n")
        f.write(f"最终测试 mAP: {metrics['mAP']:.4f}\n")
        f.write(f"最终测试精确度: {metrics['precision']:.4f}\n")
        f.write(f"最终测试召回率: {metrics['recall']:.4f}\n")
        f.write(f"最终测试F1分数: {metrics['f1_score']:.4f}\n")
        f.write(f"推理时间: {metrics['inference_time']:.2f}ms/图\n")
        f.write(f"热力图保存路径: {os.path.join(output_dir, f'heatmaps_epoch_{args.epochs}')}\n")