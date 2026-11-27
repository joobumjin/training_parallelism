import os, sys
import math
import argparse
import glob
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import utils

def draw_column_plot(
    x_data: list[str], y_datas: list[list[list[float]]], title: str, 
    y_labels: list[list[str]] | None, x_label: str, y_label: str, 
    output_file: str | None = None
):
    """
    Draws a column plot for multiple segmented datasets, with one column per 
    dataset that is split into groupings based on the dataset's segmentation.
    
    Args:
        x_data (list[str]): the x-axis categories, one for each column
        y_datas (list[list[list[float]]]): a list of datasets, where
        each element of the list is a segmented dataset, and each element of 
        that is a segment of the dataset, with one value for each column (i.e.
        the inner list has a length equal to that of `x_data`)
        title (str): the title of the plot
        y_labels (list[list[str]] | None): the optional labels for each segment 
        of the dataset, or None if not applicable
        x_label (str): the label for the x-axis
        y_label (str): the label for the y-axis
        output_file (str | None): the output file to output the plot to; 
        otherwise displayed to the user
    """
    bar_width = 0.4
    _, ax = plt.subplots(figsize=(8, 5))

    indices = np.arange(len(x_data))
    bar_shift = (1 - len(y_datas)) / 2
    for i, y_data in enumerate(y_datas):
        prev_y = np.zeros(len(x_data))
        for j, y in enumerate(y_data):
            ax.bar(indices + (i + bar_shift) * bar_width, y, bar_width, 
                   label=y_labels[i][j] if y_labels else None, alpha=0.7, bottom=prev_y)
            prev_y += np.array(y)

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(indices)
    ax.set_xticklabels(x_data)
    if y_labels is not None:
        ax.legend()
    
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    if output_file is not None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file)
    else:
        plt.show()


def plot_timeline(timelines: list[list[float]], output_file: str | None = None):
    """
    Plots a timeline of the work of each worker process for model and pipeline
    parallelism.
    
    Args:
        timelines (list[list[float]]): a list containing for each worker, by 
        ascending rank, the list of (unnormalized) times that the worker
        started/ended a forward and backward pass
        output_file (str | None): the output file to output the plot to; 
        otherwise displayed to the user
    """
    rectangles: list[tuple[float, float, float, float, str, str]] = []
    TIME_MIN, TIME_MAX = math.inf, -math.inf
    for rank, times in enumerate(timelines):
        assert len(times) % 4 == 0 # should contain start/end time of each forward and backward pass
        for i in range(0, len(times), 2):
            start, end = times[i], times[i+1]
            TIME_MIN = min(start, TIME_MIN)
            TIME_MAX = max(end, TIME_MAX)
            rectangles.append((
                start, rank-0.5, end, rank+0.5, 
                'tab:green' if i < len(times) / 2 else 'tab:blue',
                'g' if i < len(times) / 2 else 'b',
            ))
        
    _, ax = plt.subplots()
    for x_min, y_min, x_max, y_max, facecolor, edgecolor in rectangles:     
        width = x_max - x_min
        height = y_max - y_min
        ax.add_patch(Rectangle(
            (x_min - TIME_MIN, y_min), width, height, 
            alpha=0.5, facecolor=facecolor, edgecolor=edgecolor
        ))
        ax.text(x_min - TIME_MIN + width/2, y_min + height/2, f"{width:.2f}s", 
                color='black', ha='center', va='center', rotation=90)

    ax.set_xlim(-1, TIME_MAX-TIME_MIN+1)
    ax.set_ylim(-1, len(timelines))
    ax.set_xticks(range(math.ceil(TIME_MAX-TIME_MIN+1)))
    ax.set_yticks(range(len(timelines)), [f"Rank {rank}" for rank in range(len(timelines))])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Workers")
    
    plt.tight_layout()
    if output_file is not None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file)
    else:
        plt.show()
    

def load_stats(parallelism: str, num_workers: int | None) -> dict:
    """
    Loads the stored statistics for a parallelism run, optionally narrowed down
    to one with a certain number of workers.
    
    Args:
        parallelism (str): the parallelism technique ran
        num_workers (int | None): the number of workers used for a run of the
        given technique; otherwise loads the stored statistics for the run with
        the lowest number of workers
    Returns:
        dict: the stored statistics for the given run
    """
    if num_workers is not None:
        file_path = os.path.join(utils.DATA_DIR, f"stats_{parallelism}{num_workers}.json")
        try:
            with open(file_path) as f:
                return json.load(f)
        except FileNotFoundError:
            print("ERROR: could not find the stored statistics for a run with "
                  f"parallelism technique \"{parallelism}\" with {num_workers} workers")
            sys.exit(1)
    else:
        file_paths = sorted(glob.glob(os.path.join(utils.DATA_DIR, f"stats_{parallelism}*.json")))
        if len(file_paths) == 0:
            print("ERROR: could not find any stored statistics for a run with "
                  f"parallelism technique \"{parallelism}\"")
            sys.exit(1)
        with open(file_paths[0]) as f:
            return json.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CS1390 Project 1: Parallelism Techniques Plotter")
    parser.add_argument(
        "plot", type=str,
        choices=["throughput", "split_time", "timeline"],
        help="Type of plot to generate"
    )
    parser.add_argument(
        "parallelism", type=str,
        help="The parallelism techniques whose runs are to be analyzed, of the form "
             "\"<tech1>[=<num_workers>],<tech2>[=<num_workers>],...\". Each element "
             "of the comma-separated list is a parallelism technique (\"ddp\", "
             "\"fsdp\", \"model\", or \"pipeline\"), with an optional specification "
             "a run with a certain number of workers used for that technique. Example "
             "arguments include: \"ddp,model\", \"ddp=2,ddp=4\", \"pipeline\", and "
             "\"model,pipeline=4\""
    )
    parser.add_argument(
        "--output", "-o", type=str, 
        help="The (optional) comma-separated output paths for the generated plot(s). "
        "If the plot type is \"split_time\", only one output path should be specified. "
        "For all others, there should be one output path for each specified "
        "parallelism technique to analyze")
    args = parser.parse_args()
    
    # Parse and validate arguments
    VALID_TECHS = {"ddp", "fsdp", "model", "pipeline"}
    techs_dict: dict[str, list[int] | None] = {}
    techs_to_analyze: list[tuple[str, int | None]] = []
    for tech in args.parallelism.split(","):
        if tech.count("=") != 1: # no number of workers specified
            if tech not in VALID_TECHS:
                print(f"ERROR: Invalid parallelism technique: {tech}")
                sys.exit(1)
            if tech in techs_to_analyze:
                print("ERROR: Cannot distinguish between two specified instances "
                      f"of parallelism technique {tech}, number of workers must "
                      "be specified for both instances")
                sys.exit(1)
            techs_dict[tech] = None
            techs_to_analyze.append((tech, None))
        elif tech.count("=") == 1:
            tech, num_workers = tech.split("=")
            if tech not in VALID_TECHS:
                print(f"ERROR: Invalid parallelism technique: {tech}")
                sys.exit(1)
            try:
                num_workers = int(num_workers)
            except ValueError:
                print(f"ERROR: Invalid number of workers: {num_workers}")
                sys.exit(1)
            if tech in techs_to_analyze:
                if techs_to_analyze[tech] is None:
                    print("ERROR: Cannot distinguish between two specified instances "
                          f"of parallelism technique {tech}, number of workers must "
                          "be specified for both instances")
                    sys.exit(1)
                techs_dict[tech].append(num_workers)
            else:
                techs_dict[tech] = [num_workers]
            techs_to_analyze.append((tech, num_workers))
    
    output_files = args.output.split(",") if args.output is not None else None
    if args.plot == "split_time" or args.plot == "throughput":
        if args.plot == "split_time" and list(techs_dict.keys()) != ["ddp"]:
            print("ERROR: cannot generate comparison of split time for any technique besides DDP")
            sys.exit(1)
        if output_files is not None and len(output_files) != 1:
            print(f"ERROR: expected 1 output file for {args.plot.replace('_', ' ')} plot, received {len(output_files)}")
            sys.exit(1)
    else: # timeline plot
        if output_files is not None and len(output_files) != len(techs_to_analyze):
            print(f"ERROR: expected {len(techs_to_analyze)} output files for {args.plot} plot, received {len(output_files)}")
            sys.exit(1)
        
        if "ddp" in techs_dict or "fsdp" in techs_dict:
            print(f"ERROR: can only generate a timeline plot for model and pipeline parallelism runs")
            sys.exit(1)
                                            
    # Generate plots
    print("Generating plot(s)...")
    all_stats = [load_stats(*techs) for techs in techs_to_analyze]
    if args.plot == "split_time":
        output_file = output_files[0] if output_files else None
        max_workers = max(map(lambda stats: stats[utils.NUM_WORKERS], all_stats))
        y_values = []
        y_labels = []
        for stats in all_stats:
            num_workers: int = stats[utils.NUM_WORKERS]
            comp_times = [stats[str(rank)][utils.COMP_TIME] + stats[str(rank)][utils.OPT_TIME] 
                          for rank in range(num_workers)]
            comm_times = [stats[str(rank)][utils.COMM_TIME] for rank in range(num_workers)]
            padding = [0] * max(0, max_workers - num_workers)
            y_values.append([comp_times + padding, comm_times + padding])
            y_labels.append([f"Computation time (W={num_workers})", f"Communication time (W={num_workers})"])

        draw_column_plot(
            [f"Rank {rank}" for rank in range(max_workers)], y_values, 
            'Computation vs. Communication Time per Worker for DDP', 
            y_labels, "Worker Rank", "Time (s)", output_file
        ) 
    elif args.plot == "throughput":
        output_file = output_files[0] if output_files else None
        parallel_to_display = {'ddp': 'DDP', 'fsdp': 'FSDP', 'model': 'Model Parallelism', 
                               'pipeline': 'Pipeline Parallelism'}
        y_values = []
        for stats, (p, _) in zip(all_stats, techs_to_analyze):
            num_workers = stats[utils.NUM_WORKERS]
            items_processed = stats[utils.NUM_BATCHES] * (num_workers if p == 'ddp' or p == 'fsdp' else 1)
            time_taken = max([stats[str(rank)][utils.TOTAL_TIME] for rank in range(num_workers)])
            y_values.append(items_processed / time_taken)
        draw_column_plot(
            [f"{parallel_to_display[p]} (W={w})" for p, w in techs_to_analyze],
            [[y_values]], '', None, "Parallelism Techniques", 
            "Throughput (items/s)", output_file
        )
    elif args.plot == "timeline":
        output_files = output_files if output_files is not None else ([None] * len(techs_to_analyze))
        for stats, output_file in zip(all_stats, output_files):
            timelines = [] # contains the timeline for each worker, by ascending rank
            for rank in range(stats[utils.NUM_WORKERS]):
                batch_times = stats[str(rank)][utils.BATCHES_TIMES]
                # limit processing times to only that of first batch
                timelines.append(batch_times[:len(batch_times) // stats[utils.NUM_BATCHES]])
            plot_timeline(timelines, output_file)