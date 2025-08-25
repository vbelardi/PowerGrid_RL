#!/usr/bin/env python3
"""
Script pour lancer des expériences d'hyperparamètres en parallèle avec gestion des GPU.
"""

import os
import sys
import time
import json
import subprocess
import threading
import queue
from datetime import datetime
from pathlib import Path
import argparse


class ExperimentRunner:
    def __init__(self, max_parallel=4, gpu_memory_fraction=0.25):
        """
        Initialize the experiment runner.
        
        Args:
            max_parallel: Maximum number of parallel experiments
            gpu_memory_fraction: Fraction of GPU memory per process
        """
        self.max_parallel = max_parallel
        self.gpu_memory_fraction = gpu_memory_fraction
        self.running_experiments = {}
        self.completed_experiments = []
        self.failed_experiments = []
        self.experiment_queue = queue.Queue()
        self.results_lock = threading.Lock()
        
    def setup_experiment_environment(self, experiment_id, gpu_id=None):
        """Setup environment variables for an experiment."""
        env = os.environ.copy()
        
        if gpu_id is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
            # Set memory growth for TensorFlow if used
            env['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
        
        # Set PyTorch CUDA memory fraction
        env['PYTORCH_CUDA_ALLOC_CONF'] = f'max_split_size_mb:{int(1024 * self.gpu_memory_fraction)}'
        
        return env
    
    def run_single_experiment(self, experiment_args, gpu_id=None):
        """Run a single experiment in a subprocess."""
        hyperparams, experiment_id, max_steps, model_type, agent_type = experiment_args
        
        # Create temporary script for this experiment
        script_content = f'''
import sys
sys.path.append('{os.getcwd()}')

import torch
import os

# Set GPU memory fraction
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction({self.gpu_memory_fraction})

from hyperparameter_search import train_model

if __name__ == "__main__":
    hyperparams = {hyperparams}
    experiment_id = "{experiment_id}"
    max_steps = {max_steps}
    model_type = "{model_type}"
    agent_type = "{agent_type}"
    
    try:
        result = train_model(hyperparams, experiment_id, max_steps, model_type, agent_type)
        print(f"EXPERIMENT_COMPLETED: {{experiment_id}}")
    except Exception as e:
        print(f"EXPERIMENT_FAILED: {{experiment_id}} - {{str(e)}}")
        sys.exit(1)
'''
        
        # Write temporary script
        os.makedirs("temp_scripts", exist_ok=True)
        script_path = f"temp_scripts/{experiment_id}.py"
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        try:
            # Setup environment
            env = self.setup_experiment_environment(experiment_id, gpu_id)
            
            # Run experiment
            print(f"Starting experiment {experiment_id} on {'GPU ' + str(gpu_id) if gpu_id is not None else 'CPU'}")
            
            start_time = time.time()
            process = subprocess.Popen(
                [sys.executable, "-u", script_path],  # -u for unbuffered output
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                bufsize=0,  # Unbuffered
                universal_newlines=True
            )
            
            # Monitor output in real time
            output_lines = []
            while True:
                line = process.stdout.readline()
                if line == '' and process.poll() is not None:
                    break
                if line:
                    line = line.rstrip()
                    output_lines.append(line)
                    print(f"[{experiment_id}] {line}")
                    sys.stdout.flush()  # Force flush
            
            # Wait for completion
            return_code = process.wait()
            duration = time.time() - start_time
            
            with self.results_lock:
                if return_code == 0:
                    self.completed_experiments.append({
                        'experiment_id': experiment_id,
                        'duration': duration,
                        'gpu_id': gpu_id
                    })
                    print(f"✓ Experiment {experiment_id} completed in {duration:.1f}s")
                else:
                    self.failed_experiments.append({
                        'experiment_id': experiment_id,
                        'error': f"Process exited with code {return_code}",
                        'duration': duration
                    })
                    print(f"✗ Experiment {experiment_id} failed after {duration:.1f}s")
        
        finally:
            # Cleanup temporary script
            if os.path.exists(script_path):
                os.remove(script_path)
    
    def worker_thread(self, gpu_id=None):
        """Worker thread that processes experiments."""
        while True:
            try:
                experiment_args = self.experiment_queue.get(timeout=1)
                if experiment_args is None:  # Poison pill
                    break
                
                self.run_single_experiment(experiment_args, gpu_id)
                self.experiment_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Worker thread error: {e}")
                self.experiment_queue.task_done()
    
    def run_experiments(self, experiments):
        """Run all experiments with parallel execution."""
        print(f"Starting {len(experiments)} experiments with {self.max_parallel} parallel workers")
        
        # Add all experiments to queue
        for exp in experiments:
            self.experiment_queue.put(exp)
        
        # Determine GPU usage
        try:
            import torch
            gpu_count = torch.cuda.device_count()
            use_gpu = gpu_count > 0 and torch.cuda.is_available()
        except ImportError:
            gpu_count = 0
            use_gpu = False
        
        if use_gpu:
            print(f"Using {gpu_count} GPUs with {self.max_parallel} parallel processes")
            gpu_ids = list(range(min(gpu_count, self.max_parallel)))
        else:
            print(f"Using CPU only with {self.max_parallel} parallel processes")
            gpu_ids = [None] * self.max_parallel
        
        # Start worker threads
        threads = []
        for i in range(self.max_parallel):
            gpu_id = gpu_ids[i % len(gpu_ids)] if use_gpu else None
            thread = threading.Thread(target=self.worker_thread, args=(gpu_id,))
            thread.start()
            threads.append(thread)
        
        # Monitor progress
        total_experiments = len(experiments)
        start_time = time.time()
        
        while True:
            with self.results_lock:
                completed = len(self.completed_experiments)
                failed = len(self.failed_experiments)
                total_done = completed + failed
            
            if total_done >= total_experiments:
                break
            
            elapsed = time.time() - start_time
            if total_done > 0:
                avg_time = elapsed / total_done
                eta = avg_time * (total_experiments - total_done)
                print(f"Progress: {total_done}/{total_experiments} ({completed} completed, {failed} failed) "
                      f"- ETA: {eta/60:.1f}min")
            
            time.sleep(30)  # Update every 30 seconds
        
        # Signal workers to stop
        for _ in threads:
            self.experiment_queue.put(None)
        
        # Wait for all threads to finish
        for thread in threads:
            thread.join()
        
        # Print final results
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"PARALLEL EXECUTION COMPLETED")
        print(f"{'='*60}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Completed: {len(self.completed_experiments)}")
        print(f"Failed: {len(self.failed_experiments)}")
        
        if self.failed_experiments:
            print(f"\nFailed experiments:")
            for fail in self.failed_experiments:
                print(f"  {fail['experiment_id']}: {fail['error']}")


def test_vulnerability_search_all_models():
    """Test vulnerability search for all best models after training completes."""
    print(f"\n{'='*80}")
    print(f"STARTING VULNERABILITY SEARCH FOR ALL BEST MODELS")
    print(f"{'='*80}")
    
    # Import required modules
    try:
        import torch
        import copy
        import numpy as np
        import pandapower as pp
        import pandapower.networks as pn
        from PowerGridEnv import PowerGridEnv
        from Gnn import GNN
        from Gat import GAT
        from Train_GNN_PPO import obs_to_data
        import json
        from collections import defaultdict
    except ImportError as e:
        print(f"Error importing modules for vulnerability testing: {e}")
        return
    
    # Test cases for vulnerability analysis
    test_cases = ["case30", "case39", "case57",  "case300", "case1354", "case1888", "case2848", "case3120"]
    k = 5  # Search for vulnerabilities with up to 5 line removals

    # Find all best model files
    models_dir = Path("hyperparameter_results/models")
    if not models_dir.exists():
        print("No models directory found. Skipping vulnerability testing.")
        return
    
    best_model_files = list(models_dir.glob("best_model_*.pt"))
    if not best_model_files:
        print("No best model files found. Skipping vulnerability testing.")
        return
    
    print(f"Found {len(best_model_files)} best models to test for vulnerabilities")
    print(f"Test cases: {test_cases}")
    print(f"Max line removals (k): {k}")
    
    # Create vulnerability results directory
    vuln_results_dir = Path("hyperparameter_results/vulnerability_results")
    vuln_results_dir.mkdir(exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_vulnerability_results = {}
    
    # Vulnerability finder class (same logic as Simple_Compare.py)
    class VulnerabilityFinder:
        def __init__(self, case_name, k=3, vmin=0.95, vmax=1.05, max_loading=1.0):
            self.case_name = case_name
            self.k = k
            self.vmin = vmin
            self.vmax = vmax
            self.max_loading = max_loading
            
            self.orig_net = getattr(pn, case_name)()
            pp.runpp(self.orig_net)
            
            self.lines = list(self.orig_net.line.index)
            self.num_lines = len(self.lines)
            self.num_buses = len(self.orig_net.bus)
            
        def evaluate_combination(self, removed_lines):
            net = copy.deepcopy(self.orig_net)
            
            for line in removed_lines:
                net.line.at[line, 'in_service'] = False
            
            collapsed = False
            islanded = False
            
            try:
                pp.runpp(net)
                if np.isnan(net.res_bus.vm_pu.values).any():
                    islanded = True
            except pp.LoadflowNotConverged:
                collapsed = True
                
            bus_v = net.res_bus.vm_pu.values if not collapsed else np.zeros(self.num_buses)
            
            v_deviations = np.zeros_like(bus_v)
            for i, v in enumerate(bus_v):
                if not np.isnan(v):
                    if v < self.vmin:
                        v_deviations[i] = (self.vmin - v) / self.vmin
                    elif v > self.vmax:
                        v_deviations[i] = (v - self.vmax) / self.vmax
            
            bus_violation = np.sum(v_deviations ** 2) / len(bus_v)
            
            if not collapsed and not islanded:
                loadings = net.res_line.loading_percent.values / 100.0
                l_deviations = np.maximum(0, loadings - self.max_loading)
                line_violation = np.sum(l_deviations ** 2) / len(loadings)
            else:
                line_violation = 0
            
            if collapsed:
                score = 100.0
            elif islanded:
                score = 20.0
            else:
                score = (bus_violation + 1.5 * line_violation) * 10.0
            
            score *= (0.90 ** (len(removed_lines)-1))
            
            return {
                'removed_lines': removed_lines.copy(),
                'score': score,
                'collapsed': collapsed,
                'islanded': islanded,
                'bus_violation': bus_violation,
                'line_violation': line_violation
            }
    
    def find_model_vulnerabilities(model, case_name, model_name, k=3):
        """Find vulnerabilities using model guidance (same logic as Simple_Compare.py)"""
        env = PowerGridEnv(case_list=[case_name], k=k)
        model.eval()
        
        vulnerability_candidates = []
        selected_line_sets = set()
        minimal_collapse_sets = []
        
        initial_obs, _ = env.reset()
        
        print(f"  Searching vulnerabilities with {model_name} on {case_name}...")
        
        def explore_all_paths(obs, lines_removed=None, depth=0):
            if lines_removed is None:
                lines_removed = []
            
            lines_set = frozenset(lines_removed)
            if any(collapse_set.issubset(lines_set) for collapse_set in minimal_collapse_sets):
                return
                
            if depth == k:
                lines_tuple = tuple(sorted(lines_removed))
                
                if lines_tuple in selected_line_sets:
                    return
                    
                selected_line_sets.add(lines_tuple)
                
                finder = VulnerabilityFinder(case_name, k=k)
                result = finder.evaluate_combination(list(lines_removed))
                
                if result["collapsed"] or result["islanded"]:
                    minimal_collapse_sets.append(frozenset(lines_removed))
                    
                if result['score'] > 0.01:
                    vulnerability_candidates.append(result)
                
                return
            
            if lines_removed:
                lines_tuple = tuple(sorted(lines_removed))
                
                if lines_tuple not in selected_line_sets:
                    selected_line_sets.add(lines_tuple)
                    
                    finder = VulnerabilityFinder(case_name, k=len(lines_removed))
                    current_result = finder.evaluate_combination(list(lines_removed))
                    
                    if current_result["collapsed"] or current_result["islanded"]:
                        minimal_collapse_sets.append(frozenset(lines_removed))
                        
                        if current_result['score'] > 0.01:
                            vulnerability_candidates.append(current_result)
                        
                        return
                    
                    elif current_result['score'] > 0.01:
                        vulnerability_candidates.append(current_result)
            
            data = obs_to_data(obs, device=device)
            with torch.no_grad():
                logits, _ = model(data)
                mask = torch.tensor(obs["action_mask"], dtype=torch.bool, device=device)
                masked_logits = logits.masked_fill(~mask, -1e8)
                
                # Explore top-5 actions at each step
                n_actions = min(5, sum(mask).item()) 
                if n_actions == 0:
                    return
                    
                top_values, top_indices = torch.topk(masked_logits, n_actions)
                
            for i, action in enumerate(top_indices):
                action_idx = action.item()
                new_lines_removed = lines_removed + [action_idx]
                
                try:
                    new_obs, _, done, _, _ = env.step(action_idx)
                    if not done:
                        explore_all_paths(new_obs, new_lines_removed, depth + 1)
                    env.reset()
                except:
                    env.reset()
                    continue
        
        try:
            explore_all_paths(initial_obs)
        except Exception as e:
            print(f"    Error during exploration: {e}")
        
        vulnerability_candidates.sort(key=lambda x: x['score'], reverse=True)
        return vulnerability_candidates[:10]  # Return top 10 vulnerabilities
    
    # Test each model on each case
    for model_file in best_model_files:
        # Extract experiment info from filename
        filename = model_file.stem
        parts = filename.split('_')
        if len(parts) >= 3:
            model_type = parts[2]  # GNN or GAT
            exp_id = parts[3] if len(parts) > 3 else parts[2]
        else:
            continue
        
        print(f"\nTesting {filename} ({model_type})...")
        
        # Load hyperparameters from results file
        results_file = models_dir.parent / "data" / f"results_{model_type}_exp_{exp_id}.json"
        if results_file.exists():
            with open(results_file, 'r') as f:
                exp_data = json.load(f)
                hyperparams = exp_data.get('hyperparams', {})
        else:
            # Default hyperparams if file not found
            hyperparams = {
                'n_layers': 3,
                'hidden_dim': 64,
                'heads': 4 if model_type == 'GAT' else None,
                'dropout': 0.1 if model_type == 'GAT' else None
            }
        
        # Create and load model
        try:
            if model_type == 'GNN':
                model = GNN(
                    node_feat_dim=4,
                    edge_feat_dim=5,
                    hidden_dim=hyperparams.get('hidden_dim', 64),
                    n_layers=hyperparams.get('n_layers', 3)
                )
            elif model_type == 'GAT':
                model = GAT(
                    node_feat_dim=4,
                    edge_feat_dim=5,
                    hidden_dim=hyperparams.get('hidden_dim', 64),
                    n_layers=hyperparams.get('n_layers', 3),
                    heads=hyperparams.get('heads', 4),
                    dropout=hyperparams.get('dropout', 0.1)
                )
            else:
                continue
            
            model.load_state_dict(torch.load(model_file, map_location=device))
            model.to(device)
            model.eval()
            
        except Exception as e:
            print(f"  Error loading model {filename}: {e}")
            continue
        
        # Test vulnerability search on each case
        model_results = {}
        for case_name in test_cases:
            try:
                vulnerabilities = find_model_vulnerabilities(model, case_name, filename, k)
                model_results[case_name] = vulnerabilities
                
                # Print summary
                if vulnerabilities:
                    top_vuln = vulnerabilities[0]
                    print(f"    {case_name}: Found {len(vulnerabilities)} vulnerabilities, "
                          f"top score: {top_vuln['score']:.2f} "
                          f"(lines: {top_vuln['removed_lines']})")
                else:
                    print(f"    {case_name}: No significant vulnerabilities found")
                
            except Exception as e:
                print(f"  Error testing {case_name}: {e}")
                model_results[case_name] = []
        
        all_vulnerability_results[filename] = {
            'model_type': model_type,
            'experiment_id': exp_id,
            'hyperparams': hyperparams,
            'vulnerabilities': model_results
        }
        
        # Save individual model results
        model_vuln_file = vuln_results_dir / f"{filename}_vulnerabilities.json"
        with open(model_vuln_file, 'w') as f:
            json.dump(all_vulnerability_results[filename], f, indent=2)
    
    # Save consolidated results
    consolidated_file = vuln_results_dir / f"all_vulnerabilities_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(consolidated_file, 'w') as f:
        json.dump(all_vulnerability_results, f, indent=2)
    
    # Print summary comparison
    print(f"\n{'='*80}")
    print(f"VULNERABILITY SEARCH SUMMARY")
    print(f"{'='*80}")
    
    for case_name in test_cases:
        print(f"\nTop vulnerabilities found for {case_name}:")
        case_scores = []
        
        for model_name, results in all_vulnerability_results.items():
            if case_name in results['vulnerabilities'] and results['vulnerabilities'][case_name]:
                top_vuln = results['vulnerabilities'][case_name][0]
                case_scores.append((model_name, top_vuln['score'], top_vuln['removed_lines'], results['model_type']))
        
        case_scores.sort(key=lambda x: x[1], reverse=True)
        
        for i, (model_name, score, lines, model_type) in enumerate(case_scores[:5]):
            print(f"  {i+1}. {model_name} ({model_type}): score={score:.2f}, lines={lines}")
    
    print(f"\nVulnerability results saved to: {vuln_results_dir}")
    print(f"Consolidated results: {consolidated_file}")
    print(f"{'='*80}")


def load_experiment_config_PPO():
    """Load experiment configuration."""
    
    # Define hyperparameter grids directly
    hyperparameter_grid = {
        'lr': [5e-4, 1e-3, 2e-3],
        'gamma': [0.9, 0.95, 0.99, 0.997],  # Reduced for speed
        'lam': [0.9, 0.95, 0.99, 0.997],    # Reduced for speed
        'clip_eps': [0.1, 0.2, 0.3], # Reduced for speed
        'n_layers': [2, 3, 4],
        'hidden_dim': [32, 64, 128]
    }
    
    # GAT-specific hyperparameters
    gat_hyperparameter_grid = {
        'heads': [4, 8, 16],
        'dropout': [0.1, 0.2]
    }
    
    gnn_combinations = []
    gat_combinations = []
    
    baseline_params = {
        'lr': 1e-3,
        'gamma': 0.99,
        'lam': 0.95,
        'clip_eps': 0.2,
        'n_layers': 3,
        'hidden_dim': 64
    }
    
    # Add baseline
    gnn_combinations.append(baseline_params)
    
    gat_baseline_params = baseline_params.copy()
    gat_baseline_params.update({'heads': 4, 'dropout': 0.1})
    gat_combinations.append(gat_baseline_params)
    
    # Vary learning rate
    for lr in hyperparameter_grid['lr']:
        if lr != baseline_params['lr']:
            params = baseline_params.copy()
            params['lr'] = lr
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary architecture
    for n_layers in hyperparameter_grid['n_layers']:
        if n_layers != baseline_params['n_layers']:
            params = baseline_params.copy()
            params['n_layers'] = n_layers
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    for hidden_dim in hyperparameter_grid['hidden_dim']:
        if hidden_dim != baseline_params['hidden_dim']:
            params = baseline_params.copy()
            params['hidden_dim'] = hidden_dim
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary gamma
    for gamma in hyperparameter_grid['gamma']:
        if gamma != baseline_params['gamma']:
            params = baseline_params.copy()
            params['gamma'] = gamma
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary lam
    for lam in hyperparameter_grid['lam']:
        if lam != baseline_params['lam']:
            params = baseline_params.copy()
            params['lam'] = lam
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # GAT-specific variations
    for heads in gat_hyperparameter_grid['heads']:
        if heads != 4:
            params = baseline_params.copy()
            params.update({'heads': heads, 'dropout': 0.1})
            gat_combinations.append(params)
    
    for dropout in gat_hyperparameter_grid['dropout']:
        if dropout != 0.1:
            params = baseline_params.copy()
            params.update({'heads': 4, 'dropout': dropout})
            gat_combinations.append(params)
    
    # Prepare experiment list
    all_experiments = []
    
    for i, hyperparams in enumerate(gnn_combinations):
        experiment_id = f"GNN_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 12000, 'GNN', 'PPO'))
    
    for i, hyperparams in enumerate(gat_combinations):
        experiment_id = f"GAT_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 12000, 'GAT', 'PPO'))
    
    return all_experiments

def load_experiment_config_SAC():
    """Load experiment configuration."""
    
    # Define hyperparameter grids directly
    hyperparameter_grid = {
        'lr': [5e-4, 1e-3, 2e-3],
        'gamma': [0.9, 0.95, 0.99, 0.997], 
        'tau': [0.005, 0.01, 0.02],    
        'alpha': [0.1, 0.2, 0.3],     
        'n_layers': [2, 3, 4],
        'hidden_dim': [32, 64, 128]
    }
    
    # GAT-specific hyperparameters
    gat_hyperparameter_grid = {
        'heads': [4, 8, 16],
        'dropout': [0.1, 0.2]
    }
    
    gnn_combinations = []
    gat_combinations = []
    
    baseline_params = {
        'lr': 1e-3,
        'gamma': 0.99,
        'tau': 0.01,
        'alpha': 0.2,
        'n_layers': 3,
        'hidden_dim': 64
    }
    
    # Add baseline
    gnn_combinations.append(baseline_params)
    
    gat_baseline_params = baseline_params.copy()
    gat_baseline_params.update({'heads': 4, 'dropout': 0.1})
    gat_combinations.append(gat_baseline_params)
    
    # Vary learning rate
    for lr in hyperparameter_grid['lr']:
        if lr != baseline_params['lr']:
            params = baseline_params.copy()
            params['lr'] = lr
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary architecture
    for n_layers in hyperparameter_grid['n_layers']:
        if n_layers != baseline_params['n_layers']:
            params = baseline_params.copy()
            params['n_layers'] = n_layers
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    for hidden_dim in hyperparameter_grid['hidden_dim']:
        if hidden_dim != baseline_params['hidden_dim']:
            params = baseline_params.copy()
            params['hidden_dim'] = hidden_dim
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary gamma
    for gamma in hyperparameter_grid['gamma']:
        if gamma != baseline_params['gamma']:
            params = baseline_params.copy()
            params['gamma'] = gamma
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary lam
    for lam in hyperparameter_grid['lam']:
        if lam != baseline_params['lam']:
            params = baseline_params.copy()
            params['lam'] = lam
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # GAT-specific variations
    for heads in gat_hyperparameter_grid['heads']:
        if heads != 4:
            params = baseline_params.copy()
            params.update({'heads': heads, 'dropout': 0.1})
            gat_combinations.append(params)
    
    for dropout in gat_hyperparameter_grid['dropout']:
        if dropout != 0.1:
            params = baseline_params.copy()
            params.update({'heads': 4, 'dropout': dropout})
            gat_combinations.append(params)
    
    # Prepare experiment list
    all_experiments = []
    
    for i, hyperparams in enumerate(gnn_combinations):
        experiment_id = f"GNN_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 50000, 'GNN', 'SAC'))
    
    for i, hyperparams in enumerate(gat_combinations):
        experiment_id = f"GAT_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 50000, 'GAT', 'SAC'))
    
    return all_experiments


def main():
    parser = argparse.ArgumentParser(description='Run hyperparameter experiments in parallel')
    parser.add_argument('--parallel', type=int, default=4,
                       help='Number of parallel processes (default: 4)')
    parser.add_argument('--gpu-memory', type=float, default=0.25,
                       help='GPU memory fraction per process (default: 0.25)')
    parser.add_argument('--skip-vulnerability-search', action='store_true',
                       help='Skip automatic vulnerability search after training')
    parser.add_argument('--model-type', type=str, choices=['PPO', 'SAC'], default='PPO',
                       help='Type of model to train (default: PPO)')
    
    
    args = parser.parse_args()
    
    # Check if CUDA is available
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count()
        print(f"CUDA available: {gpu_available}")
        if gpu_available:
            print(f"GPU count: {gpu_count}")
    except ImportError:
        print("PyTorch not available, using CPU only")
        gpu_available = False
    
    # Create results directory
    # os.makedirs("hyperparameter_results", exist_ok=True)
    
    # Load experiments
    print("Loading experiment configurations...")
    experiments = load_experiment_config_PPO() if args.model_type == 'PPO' else load_experiment_config_SAC()
    print(f"Loaded {len(experiments)} experiments")
    
    # Create and run experiment runner
    runner = ExperimentRunner(
        max_parallel=args.parallel,
        gpu_memory_fraction=args.gpu_memory
    )
    
    runner.run_experiments(experiments)
    
    # Automatic vulnerability search after training
    if not args.skip_vulnerability_search:
        print("\nTraining completed! Starting automatic vulnerability search...")
        try:
            test_vulnerability_search_all_models()
        except Exception as e:
            print(f"Error during vulnerability search: {e}")
            print("Vulnerability search failed, but training results are still available.")
    else:
        print("\nTraining completed! Skipping vulnerability search (--skip-vulnerability-search flag used).")


if __name__ == "__main__":
    main()