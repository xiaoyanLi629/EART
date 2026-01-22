import logging
from model import create_model

def backbone_freeze(model, args):
    logger = logging.getLogger(__name__)
    logger.info(f"冻结骨干网络参数: {args.freeze_backbone}")
    if args.freeze_backbone and args.model_type in ['basic', 'embodied', 'embodied_adv', 'embodied_iiet']:
        logger.info("冻结骨干网络参数...")
        if args.model_type == 'basic':
            for param in model.backbone.parameters():
                param.requires_grad = False
        elif args.model_type == 'embodied':
            for param in model.base_detector.backbone.parameters():
                param.requires_grad = False
        elif args.model_type == 'embodied_adv':
            for param in model.base_embodied.base_detector.backbone.parameters():
                param.requires_grad = False
        elif args.model_type == 'embodied_iiet':
            for param in model.base_embodied_adv.base_embodied.base_detector.backbone.parameters():
                param.requires_grad = False
        elif args.model_type == 'embodied_eart':
            for param in model.base_embodied_adv.base_embodied.base_detector.backbone.parameters():
                param.requires_grad = False
    
    return model