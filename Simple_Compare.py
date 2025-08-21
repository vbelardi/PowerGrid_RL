import torch
import numpy as np
import argparse
import copy
import time
from collections import defaultdict
from tqdm import tqdm
import pandapower as pp
import pandapower.networks as pn

from PowerGridEnv import PowerGridEnv
from Gnn import GNN
from Gat import GAT
from Train_GNN_PPO import obs_to_data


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
    device = next(model.parameters()).device
    env = PowerGridEnv(case_list=[case_name], k=k)
    
    model.eval()
    
    vulnerability_candidates = []
    selected_line_sets = set()
    minimal_collapse_sets = []
    
    initial_obs, _ = env.reset()
    
    print(f"Searching vulnerabilities with {model_name} using graph exploration...")
    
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
            
            # Explore top-5 actions at each step like Test_and_compare.py
            n_actions = min(5, sum(mask).item()) 
            if n_actions == 0:
                return
                
            top_values, top_indices = torch.topk(masked_logits, n_actions)
            
        for i, action in enumerate(top_indices):
            action = action.item()
            line_id = env.all_line_ids[action]
            
            if line_id in lines_removed:
                continue
                
            try:
                env_copy = copy.deepcopy(env)
                env_copy.load_state(obs)
            except Exception:
                continue
            
            new_lines = lines_removed + [line_id]
            new_lines_set = frozenset(new_lines)
            
            if any(collapse_set.issubset(new_lines_set) for collapse_set in minimal_collapse_sets):
                continue
                
            if tuple(sorted(new_lines)) in selected_line_sets:
                continue
            
            try:
                new_obs, reward, done, _, info = env_copy.step(action)
            except Exception:
                continue
            
            explore_all_paths(new_obs, new_lines, depth + 1)
    
    try:
        explore_all_paths(initial_obs)
    except Exception as e:
        print(f"Error in exploration for {model_name}: {e}")
        return []
    
    vulnerability_candidates.sort(key=lambda x: x['score'], reverse=True)
    return vulnerability_candidates


def print_results(gnn_vulns, gat_vulns, case_name):
    """Print comparison results."""
    print("\n" + "="*100)
    print(f"TOP 5 VULNERABILITIES COMPARISON - {case_name.upper()}")
    print("="*100)
    
    print(f"\n{'GNN MODEL':<50} {'GAT MODEL'}")
    print("-"*50 + " " + "-"*50)
    
    for i in range(5):
        if i < len(gnn_vulns):
            gnn_v = gnn_vulns[i]
            gnn_lines = str(gnn_v['removed_lines'])
            gnn_score = gnn_v['score']
            gnn_status = "COLLAPSED" if gnn_v['collapsed'] else "ISLANDED" if gnn_v['islanded'] else "STRESSED"
            gnn_info = f"Lines: {gnn_lines[:25]}{'...' if len(gnn_lines) > 25 else ''}"
            gnn_details = f"Score: {gnn_score:.2f} ({gnn_status})"
        else:
            gnn_info = "N/A"
            gnn_details = ""
        
        if i < len(gat_vulns):
            gat_v = gat_vulns[i]
            gat_lines = str(gat_v['removed_lines'])
            gat_score = gat_v['score']
            gat_status = "COLLAPSED" if gat_v['collapsed'] else "ISLANDED" if gat_v['islanded'] else "STRESSED"
            gat_info = f"Lines: {gat_lines[:25]}{'...' if len(gat_lines) > 25 else ''}"
            gat_details = f"Score: {gat_score:.2f} ({gat_status})"
        else:
            gat_info = "N/A"
            gat_details = ""
        
        print(f"{i+1}. {gnn_info:<46} {i+1}. {gat_info}")
        print(f"   {gnn_details:<46}    {gat_details}")
        print()


def detailed_vulnerability_info(vulns, model_name):
    """Print detailed info for top 5 vulnerabilities."""
    print(f"\nDETAILED {model_name.upper()} RESULTS:")
    print("-" * 60)
    
    for i, v in enumerate(vulns[:5]):
        status = "COLLAPSED" if v['collapsed'] else "ISLANDED" if v['islanded'] else "STRESSED"
        print(f"{i+1}. Score: {v['score']:.2f} - Status: {status}")
        print(f"   Lines removed: {v['removed_lines']}")
        print(f"   Bus violations: {v['bus_violation']:.6f}")
        print(f"   Line violations: {v['line_violation']:.6f}")
        print()


def compare_overlap(gnn_vulns, gat_vulns):
    """Compare overlap between GNN and GAT findings."""
    print("\nOVERLAP ANALYSIS:")
    print("-" * 60)
    
    gnn_sets = [frozenset(v['removed_lines']) for v in gnn_vulns[:5]]
    gat_sets = [frozenset(v['removed_lines']) for v in gat_vulns[:5]]
    
    matches = []
    for i, gnn_set in enumerate(gnn_sets):
        for j, gat_set in enumerate(gat_sets):
            if gnn_set == gat_set:
                matches.append((i, j, gnn_vulns[i], gat_vulns[j]))
    
    if matches:
        print(f"Found {len(matches)} common vulnerabilities in top 5:")
        for gnn_idx, gat_idx, gnn_v, gat_v in matches:
            print(f"  • Vulnerability: {gnn_v['removed_lines']}")
            print(f"    GNN rank #{gnn_idx+1} (score: {gnn_v['score']:.2f})")
            print(f"    GAT rank #{gat_idx+1} (score: {gat_v['score']:.2f})")
            print()
    else:
        print("No common vulnerabilities found in top 5 results.")
    
    # Unique findings
    gnn_unique = [v for i, v in enumerate(gnn_vulns[:5]) 
                  if frozenset(v['removed_lines']) not in gat_sets]
    gat_unique = [v for i, v in enumerate(gat_vulns[:5]) 
                  if frozenset(v['removed_lines']) not in gnn_sets]
    
    print(f"\nGNN found {len(gnn_unique)} unique vulnerabilities")
    print(f"GAT found {len(gat_unique)} unique vulnerabilities")


def main():
    parser = argparse.ArgumentParser(description='Compare GNN and GAT vulnerability finding using comprehensive search')
    parser.add_argument('--case', type=str, default='case14',
                        help='Power grid case (default: case14)')
    parser.add_argument('--k', type=int, default=3,
                        help='Max lines to remove (default: 3)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print(f"Testing comprehensive vulnerability search on {args.case}")
    print(f"Maximum lines to remove: {args.k}")
    
    # Load models
    try:
        print("\nLoading GNN model...")
        gnn_model = GNN(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3)
        gnn_model.load_state_dict(torch.load("best_power_grid_model.pt", map_location=device))
        gnn_model.to(device)
        
        print("Loading GAT model...")
        gat_model = GAT(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3, heads=4, dropout=0.1)
        gat_model.load_state_dict(torch.load("best_power_grid_gat_model.pt", map_location=device))
        gat_model.to(device)
        
    except FileNotFoundError as e:
        print(f"Error loading model: {e}")
        print("Please ensure both model files exist:")
        print("- best_power_grid_model.pt (GNN)")
        print("- best_power_grid_gat_model.pt (GAT)")
        return
    
    # Find vulnerabilities using comprehensive search
    print(f"\nStarting comprehensive vulnerability search...")
    
    start_time = time.time()
    gnn_vulnerabilities = find_model_vulnerabilities(gnn_model, args.case, "GNN", args.k)
    gnn_time = time.time() - start_time
    
    start_time = time.time()
    gat_vulnerabilities = find_model_vulnerabilities(gat_model, args.case, "GAT", args.k)
    gat_time = time.time() - start_time
    
    # Print comparison results
    print_results(gnn_vulnerabilities, gat_vulnerabilities, args.case)
    
    # Print detailed results
    detailed_vulnerability_info(gnn_vulnerabilities, "GNN")
    detailed_vulnerability_info(gat_vulnerabilities, "GAT")
    
    # Compare overlap
    compare_overlap(gnn_vulnerabilities, gat_vulnerabilities)
    
    # Performance summary
    print(f"\nPERFORMANCE SUMMARY:")
    print("-" * 60)
    print(f"GNN search time: {gnn_time:.2f} seconds")
    print(f"GAT search time: {gat_time:.2f} seconds")
    print(f"GNN found {len(gnn_vulnerabilities)} total vulnerabilities")
    print(f"GAT found {len(gat_vulnerabilities)} total vulnerabilities")
    
    # Collapse statistics
    gnn_collapses = sum(1 for v in gnn_vulnerabilities[:5] if v['collapsed'])
    gat_collapses = sum(1 for v in gat_vulnerabilities[:5] if v['collapsed'])
    
    print(f"\nCOLLAPSE ANALYSIS (Top 5):")
    print(f"GNN: {gnn_collapses}/5 vulnerabilities caused collapse")
    print(f"GAT: {gat_collapses}/5 vulnerabilities caused collapse")
    
    if gnn_vulnerabilities and gat_vulnerabilities:
        gnn_avg_score = np.mean([v['score'] for v in gnn_vulnerabilities[:5]])
        gat_avg_score = np.mean([v['score'] for v in gat_vulnerabilities[:5]])
        
        print(f"\nAVERAGE VULNERABILITY SCORES (Top 5):")
        print(f"GNN: {gnn_avg_score:.2f}")
        print(f"GAT: {gat_avg_score:.2f}")
        
        if gnn_avg_score > gat_avg_score:
            print(f"GNN found more critical vulnerabilities on average")
        elif gat_avg_score > gnn_avg_score:
            print(f"GAT found more critical vulnerabilities on average")
        else:
            print(f"Both models found vulnerabilities of similar criticality")


if __name__ == "__main__":
    main()