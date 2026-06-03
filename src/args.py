import argparse
import ast

def train_parse_args():
    train_parser = argparse.ArgumentParser(description='Image classification train')
    train_parser.add_argument('--platform', type=str, default="CPU", choices=("CPU", "GPU", "Ascend"),
                              help='run platform, only support CPU, GPU and Ascend')
    train_parser.add_argument('--dataset_path', type=str, default="./data", help='Dataset path')
    train_parser.add_argument('--pretrain_ckpt', type=str, default="",
                              help='Pretrained checkpoint path for fine tune or incremental learning')
    train_parser.add_argument('--freeze_layer', type=str, default="none", choices=["none", "backbone"],
                              help="freeze the weights of network from start to which layers")
    train_parser.add_argument('--run_distribute', type=ast.literal_eval, default=False, help='Run distribute')
    train_parser.add_argument('--epoch_size', type=int, default=20, help='Number of training epochs')
    train_parser.add_argument('--num_classes', type=int, default=26, help='Number of classification classes')
    train_parser.add_argument('--eval_dataset_path', type=str, default="", 
                              help='Evaluation dataset path (optional)')
    train_args = train_parser.parse_args()
    train_args.is_training = True
    return train_args

def launch_parse_args():
    launch_parser = argparse.ArgumentParser(description='launch train script')
    launch_parser.add_argument('--nproc_per_node', type=int, default=1)
    launch_parser.add_argument('--visible_devices', type=str, default='0')
    launch_parser.add_argument('--training_script', type=str)
    launch_parser.add_argument('--training_script_args', type=str, nargs='+')
    return launch_parser.parse_args()

def eval_parse_args():
    eval_parser = argparse.ArgumentParser(description='Image classification eval')
    eval_parser.add_argument('--platform', type=str, default="CPU", choices=("CPU", "GPU", "Ascend"),
                              help='run platform, only support CPU, GPU and Ascend')
    eval_parser.add_argument('--dataset_path', type=str, default="./data", help='Dataset path')
    eval_parser.add_argument('--pretrain_ckpt', type=str, default="",
                              help='Pretrained checkpoint path for fine tune or incremental learning')
    eval_parser.add_argument('--num_classes', type=int, default=26, help='Number of classification classes')
    eval_parser.add_argument('--run_distribute', type=ast.literal_eval, default=False, help='Run distribute')
    eval_args = eval_parser.parse_args()
    eval_args.is_training = False
    return eval_args