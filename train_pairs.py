"""Train small RGB prediction, flow or depth baselines with the released splits."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from smf.dataset import FlowPairs


def epoch(net, batches, task, device, optimizer, limit):
    net.train(optimizer is not None)
    total = count = 0
    with torch.set_grad_enabled(net.training):
        for step, batch in enumerate(batches, 1):
            rgb = batch["rgb"].to(device)
            if task == "flow":
                inputs = torch.cat([rgb, batch["next_rgb"].to(device)], dim=1)
                error = (net(inputs) - batch["flow"].to(device)).abs()
                error = error.masked_select(batch["valid"].to(device).unsqueeze(1))
            else:
                target = batch["next_rgb" if task == "next_rgb" else "depth_m"].to(device)
                error = (net(rgb) - target).abs()
            if error.numel():
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    error.mean().backward()
                    optimizer.step()
                total += error.detach().sum().item()
                count += error.numel()
            if limit and step >= limit:
                break
    if not count:
        raise ValueError("No eligible training or validation values")
    return total / count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--task", choices=["next_rgb","flow","depth"], default="next_rgb")
    p.add_argument("--product", choices=["rgb","triplet100","triplet_all"])
    p.add_argument("--offset", type=int, choices=[1,3,9], default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=0, help="Per split per epoch; zero uses all pairs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    product = args.product or ("rgb" if args.task=="next_rgb" else "triplet100")
    if product=="rgb" and args.task!="next_rgb":
        p.error("Flow and depth targets require a triplet product")
    if min(args.epochs,args.batch_size)<1 or min(args.workers,args.max_batches)<0:
        p.error("Invalid epoch, batch or worker count")
    if args.output.exists():
        p.error("Choose a new checkpoint path")
    torch.manual_seed(721)
    loaders = [DataLoader(FlowPairs(args.root, split, product, args.offset),
                          batch_size=args.batch_size, shuffle=train, num_workers=args.workers)
               for train,split in [(True,"train_matched"),(False,"val_matched")]]
    channels = {"next_rgb":3,"flow":2,"depth":1}
    net = nn.Sequential(nn.Conv2d(6 if args.task=="flow" else 3,16,5,padding=2),
                        nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),
                        nn.Conv2d(16,channels[args.task],1)).to(args.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    for i in range(args.epochs):
        train = epoch(net,loaders[0],args.task,args.device,opt,args.max_batches)
        val = epoch(net,loaders[1],args.task,args.device,None,args.max_batches)
        print(f"Epoch {i+1}: train MAE {train:.6g}, validation MAE {val:.6g}",flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(weights=net.state_dict(),task=args.task,product=product,offset=args.offset),args.output)


if __name__=="__main__":
    main()
