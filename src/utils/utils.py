import warnings
from importlib.util import find_spec
from typing import Any, Callable, Dict, Optional, Tuple

from omegaconf import DictConfig

from src.utils import pylogger, rich_utils

log = pylogger.RankedLogger(__name__, rank_zero_only=True)

import matplotlib.pyplot as plt
plt.ioff()
import wandb

def extras(cfg: DictConfig) -> None:
    """Applies optional utilities before the task is started.

    Utilities:
        - Ignoring python warnings
        - Setting tags from command line
        - Rich config printing

    :param cfg: A DictConfig object containing the config tree.
    """
    # return if no `extras` config
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    # disable python warnings
    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    # prompt user to input tags from command line if none are provided in the config
    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        rich_utils.enforce_tags(cfg, save_to_file=True)

    # pretty print config tree using Rich library
    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        rich_utils.print_config_tree(cfg, resolve=True, save_to_file=True)


def task_wrapper(task_func: Callable) -> Callable:
    """Optional decorator that controls the failure behavior when executing the task function.

    This wrapper can be used to:
        - make sure loggers are closed even if the task function raises an exception (prevents multirun failure)
        - save the exception to a `.log` file
        - mark the run as failed with a dedicated file in the `logs/` folder (so we can find and rerun it later)
        - etc. (adjust depending on your needs)

    Example:
    ```
    @utils.task_wrapper
    def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ...
        return metric_dict, object_dict
    ```

    :param task_func: The task function to be wrapped.

    :return: The wrapped task function.
    """

    def wrap(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # execute the task
        try:
            metric_dict, object_dict = task_func(cfg=cfg)

        # things to do if exception occurs
        except Exception as ex:
            # save exception to `.log` file
            log.exception("")

            # some hyperparameter combinations might be invalid or cause out-of-memory errors
            # so when using hparam search plugins like Optuna, you might want to disable
            # raising the below exception to avoid multirun failure
            raise ex

        # things to always do after either success or exception
        finally:
            # display output dir path in terminal
            log.info(f"Output dir: {cfg.paths.output_dir}")

            # always close wandb run (even if exception occurs so multirun won't fail)
            if find_spec("wandb"):  # check if wandb is installed
                import wandb

                if wandb.run:
                    log.info("Closing wandb!")
                    wandb.finish()

        return metric_dict, object_dict

    return wrap


def get_metric_value(metric_dict: Dict[str, Any], metric_name: Optional[str]) -> Optional[float]:
    """Safely retrieves value of the metric logged in LightningModule.

    :param metric_dict: A dict containing metric values.
    :param metric_name: If provided, the name of the metric to retrieve.
    :return: If a metric name was provided, the value of the metric.
    """
    if not metric_name:
        log.info("Metric name is None! Skipping metric value retrieval...")
        return None

    if metric_name not in metric_dict:
        raise Exception(
            f"Metric value not found! <metric_name={metric_name}>\n"
            "Make sure metric name logged in LightningModule is correct!\n"
            "Make sure `optimized_metric` name in `hparams_search` config is correct!"
        )

    metric_value = metric_dict[metric_name].item()
    log.info(f"Retrieved metric value! <{metric_name}={metric_value}>")

    return metric_value


def plot_sample_wandb(logger, predictions, labels, plot_name, debug=False):      
    # try to get rid of debug spam
    if debug:
        import logging
        logging.getLogger('matplotlib.font_manager').disabled = True
        logging.getLogger('PIL').disabled = True
   
    fig, ax = plt.subplots()
    ax.plot(predictions,'r-',label='Pred')
    ax.plot(labels,'k-',label='Label')
    ax.legend()
    ax.set_ylabel('Force')
    # plt.savefig(f'{os.environ.get("LOG_DIR")}/logs/debug_plot.png', bbox_inches='tight')
    if debug:
        import os
        plot_file = f'{os.environ.get("PROJECT_ROOT")}/debug_plot_{plot_name}.png'
        print(f'Saving locally during debug to {plot_file}')
        fig.savefig(plot_file, bbox_inches='tight')
    else:
        logger.experiment.log({plot_name : wandb.Image(fig)})
    plt.clf()
    plt.cla()
    plt.close('all')

def parse_log_id(args: list, cfg: DictConfig):
    """
    Generate an id for the specific configuration combination that allows grouping for wandb 
    """
    args[0] = args[0].split('/')[-1]
    substrings_to_remove = ['data.cfg.', 'model.cfg.', 'trainer.','.py', 'experiment=','--multirun', '-m','fold=0,1,2,3,4','${paths.data_dir}/splits/nestedCVALNew/']
    args = [parse_args_wandb_group(entry, substrings_to_remove) for entry in args]
    args = [x for x in args if x] # remove empty strings
    # args.append(time.strftime("-%Y%m%d"))
    group_name = '_'.join(args)
    # group_id = generate_cfg_group_id(cfg)
    group_id = cfg.paths.output_dir.split('/') # hydra output dir identical for whole sweep
    group_id = group_id[-2] if 'multiruns' in group_id else group_id[-1]
    
    # number of chars is limited, otherwise crashes
    group_name = f'{group_name[:108]}_{group_id}'
    if len(group_name) > 128:
        raise ValueError("Wandb Group names only support 128 characters")
    return group_name

def parse_args_wandb_group(string, substrings, abbreviate_after_chars=3):
    """
    Abbreviates args and removes unwanted substrings
    """
    for substring in substrings:
        string = string.replace(substring, '')
    if '=' in string:
        string = abbreviate_commands(string,max_chars=abbreviate_after_chars)
    return string

def abbreviate_commands(string,max_chars=3):
    parts = string.split('=')
    # Abbreviate substrings before and after '=' delimiter
    parts[0] = abbreviate(parts[0])
    if len(parts) > 1:
        parts[1] = abbreviate(parts[1],max_chars=max_chars)
    parts = '='.join(parts)
    return parts

def abbreviate(substring,max_chars=3):
    # Split the substring by '_' and apply abbreviation
    parts = substring.split('_')
    for i, part in enumerate(parts):
        if part.isnumeric() or part.replace('[','').replace(']','').isnumeric():
            continue
        if len(part) > max_chars:
            parts[i] = part[:max_chars]  # keep only the first n characters
    return '_'.join(parts)