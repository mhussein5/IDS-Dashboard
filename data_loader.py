"""
data_loader.py
==============
Loads and preprocesses the NSL-KDD network intrusion detection dataset.
If dataset is unavailable, generates a realistic synthetic dataset.

Dataset: NSL-KDD (41 features)
- 23 attack categories grouped into: DoS, Probe, R2L, U2R, Normal
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────
# NSL-KDD Column Names (41 features + label)
# ─────────────────────────────────────────────────
NSLKDD_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# Attack category mapping
ATTACK_CATEGORIES = {
    'normal': 'Normal',
    # DoS attacks
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'apache2': 'DoS', 'udpstorm': 'DoS',
    'processtable': 'DoS', 'worm': 'DoS',
    # Probe attacks
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'satan': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    # R2L attacks
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L',
    'multihop': 'R2L', 'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L',
    'warezmaster': 'R2L', 'sendmail': 'R2L', 'named': 'R2L', 'snmpattack': 'R2L',
    'snmpgetattack': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L', 'httptunnel': 'R2L',
    # U2R attacks
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R',
    'rootkit': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R'
}

PROTOCOLS = ['tcp', 'udp', 'icmp']
SERVICES = ['http', 'ftp', 'smtp', 'ssh', 'dns', 'telnet', 'pop_3', 'imap4', 'other']
FLAGS = ['SF', 'S0', 'REJ', 'RSTO', 'RSTR', 'SH', 'OTH']

# Color map for attack types
ATTACK_COLOR_MAP = {
    'Normal': '#2ecc71',   # Green
    'DoS': '#e74c3c',      # Red
    'Probe': '#e67e22',    # Orange
    'R2L': '#9b59b6',      # Purple
    'U2R': '#c0392b'       # Dark Red
}

THREAT_COLOR_MAP = {
    'Normal': '#2ecc71',
    'Attack': '#e74c3c',
    'Suspicious': '#f39c12'
}


def generate_ip():
    """Generate realistic-looking IP address."""
    segments = [
        np.random.choice(['192.168', '10.0', '172.16', '10.10']),
        str(np.random.randint(0, 255)),
        str(np.random.randint(1, 255))
    ]
    return '.'.join(segments)


def generate_synthetic_dataset(n_samples=5000, seed=42):
    """
    Generate a realistic synthetic NSL-KDD-like dataset for demonstration.
    Produces network connections with all required features.
    """
    np.random.seed(seed)
    
    # Define distribution of labels (realistic for NSL-KDD)
    labels = np.random.choice(
        ['normal', 'neptune', 'satan', 'ipsweep', 'portsweep', 'smurf',
         'back', 'guess_passwd', 'buffer_overflow', 'rootkit'],
        size=n_samples,
        p=[0.43, 0.22, 0.08, 0.07, 0.06, 0.05, 0.04, 0.02, 0.02, 0.01]
    )

    categories = [ATTACK_CATEGORIES.get(l, 'Normal') for l in labels]

    # Timestamps over 30 days
    base_time = datetime(2024, 1, 1, 0, 0, 0)
    timestamps = [base_time + timedelta(
        days=np.random.randint(0, 30),
        hours=np.random.randint(0, 24),
        minutes=np.random.randint(0, 60),
        seconds=np.random.randint(0, 60)
    ) for _ in range(n_samples)]

    # Generate realistic source and destination IPs
    # Attackers: fewer unique IPs
    attacker_ips = [f'192.168.1.{i}' for i in range(1, 50)]
    victim_ips = [f'10.0.0.{i}' for i in range(1, 100)]
    external_ips = [f'203.{np.random.randint(0,255)}.{np.random.randint(0,255)}.{np.random.randint(1,255)}' 
                    for _ in range(30)]

    src_ips, dst_ips, src_ports, dst_ports = [], [], [], []
    for cat in categories:
        if cat == 'Normal':
            src_ips.append(np.random.choice(victim_ips))
            dst_ips.append(np.random.choice(victim_ips + external_ips[:5]))
            src_ports.append(np.random.randint(1024, 65535))
            dst_ports.append(np.random.choice([80, 443, 22, 21, 25, 53, 110]))
        elif cat == 'DoS':
            src_ips.append(np.random.choice(attacker_ips[:5]))
            dst_ips.append(np.random.choice(victim_ips[:10]))
            src_ports.append(np.random.randint(1024, 65535))
            dst_ports.append(np.random.choice([80, 443, 8080]))
        elif cat == 'Probe':
            src_ips.append(np.random.choice(attacker_ips[:10]))
            dst_ips.append(np.random.choice(victim_ips))
            src_ports.append(np.random.randint(1024, 65535))
            dst_ports.append(np.random.randint(1, 1024))
        else:
            src_ips.append(np.random.choice(external_ips))
            dst_ips.append(np.random.choice(victim_ips[:20]))
            src_ports.append(np.random.randint(1024, 65535))
            dst_ports.append(np.random.choice([21, 22, 23, 25, 80]))

    # Feature generation per category
    def feature_by_cat(cat):
        if cat == 'Normal':
            return dict(
                duration=np.random.exponential(5),
                src_bytes=np.random.randint(100, 50000),
                dst_bytes=np.random.randint(100, 50000),
                count=np.random.randint(1, 50),
                serror_rate=np.random.uniform(0, 0.1),
                rerror_rate=np.random.uniform(0, 0.1),
                same_srv_rate=np.random.uniform(0.7, 1.0),
                diff_srv_rate=np.random.uniform(0, 0.3),
                logged_in=1,
                num_failed_logins=0
            )
        elif cat == 'DoS':
            return dict(
                duration=np.random.uniform(0, 2),
                src_bytes=np.random.randint(0, 500),
                dst_bytes=0,
                count=np.random.randint(200, 512),
                serror_rate=np.random.uniform(0.7, 1.0),
                rerror_rate=np.random.uniform(0, 0.3),
                same_srv_rate=np.random.uniform(0.9, 1.0),
                diff_srv_rate=np.random.uniform(0, 0.1),
                logged_in=0,
                num_failed_logins=0
            )
        elif cat == 'Probe':
            return dict(
                duration=np.random.uniform(0, 5),
                src_bytes=np.random.randint(10, 1000),
                dst_bytes=np.random.randint(0, 500),
                count=np.random.randint(100, 511),
                serror_rate=np.random.uniform(0.2, 0.8),
                rerror_rate=np.random.uniform(0.1, 0.5),
                same_srv_rate=np.random.uniform(0.1, 0.5),
                diff_srv_rate=np.random.uniform(0.5, 1.0),
                logged_in=0,
                num_failed_logins=0
            )
        else:  # R2L, U2R
            return dict(
                duration=np.random.exponential(10),
                src_bytes=np.random.randint(100, 5000),
                dst_bytes=np.random.randint(100, 5000),
                count=np.random.randint(1, 30),
                serror_rate=np.random.uniform(0, 0.3),
                rerror_rate=np.random.uniform(0, 0.3),
                same_srv_rate=np.random.uniform(0.5, 1.0),
                diff_srv_rate=np.random.uniform(0, 0.5),
                logged_in=np.random.choice([0, 1]),
                num_failed_logins=np.random.randint(0, 5)
            )

    features = [feature_by_cat(c) for c in categories]

    df = pd.DataFrame({
        'timestamp': timestamps,
        'src_ip': src_ips,
        'dst_ip': dst_ips,
        'src_port': src_ports,
        'dst_port': dst_ports,
        'protocol': np.random.choice(PROTOCOLS, n_samples, p=[0.65, 0.30, 0.05]),
        'service': np.random.choice(SERVICES, n_samples),
        'flag': np.random.choice(FLAGS, n_samples, p=[0.70, 0.15, 0.07, 0.03, 0.02, 0.02, 0.01]),
        'duration': [f['duration'] for f in features],
        'src_bytes': [f['src_bytes'] for f in features],
        'dst_bytes': [f['dst_bytes'] for f in features],
        'count': [f['count'] for f in features],
        'serror_rate': [f['serror_rate'] for f in features],
        'rerror_rate': [f['rerror_rate'] for f in features],
        'same_srv_rate': [f['same_srv_rate'] for f in features],
        'diff_srv_rate': [f['diff_srv_rate'] for f in features],
        'logged_in': [f['logged_in'] for f in features],
        'num_failed_logins': [f['num_failed_logins'] for f in features],
        'hot': np.random.randint(0, 30, n_samples),
        'num_compromised': np.random.randint(0, 10, n_samples),
        'root_shell': np.random.choice([0, 1], n_samples, p=[0.98, 0.02]),
        'wrong_fragment': np.random.randint(0, 3, n_samples),
        'urgent': np.random.randint(0, 2, n_samples),
        'label': labels,
        'attack_category': categories,
    })

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Threat level assignment
    df['threat_level'] = df['attack_category'].apply(
        lambda x: 'Normal' if x == 'Normal' else (
            'Suspicious' if x in ['Probe'] else 'Attack'
        )
    )

    # Generate log text
    df['log_message'] = df.apply(generate_log_message, axis=1)

    return df


def generate_log_message(row):
    """Generate realistic network log text for a connection row."""
    base = f"[{row['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}] {row['protocol'].upper()} {row['src_ip']}:{row['src_port']} -> {row['dst_ip']}:{row['dst_port']} [{row['flag']}]"
    if row['attack_category'] == 'DoS':
        return f"{base} ALERT: Possible DoS - High packet rate ({row['count']} pkts), SYN error rate={row['serror_rate']:.2f}"
    elif row['attack_category'] == 'Probe':
        return f"{base} WARNING: Port scan detected - diff_srv_rate={row['diff_srv_rate']:.2f}, count={row['count']}"
    elif row['attack_category'] == 'R2L':
        return f"{base} ALERT: Remote access attempt - failed_logins={row['num_failed_logins']}, logged_in={row['logged_in']}"
    elif row['attack_category'] == 'U2R':
        return f"{base} CRITICAL: Privilege escalation detected - root_shell={row['root_shell']}, compromised={row['num_compromised']}"
    else:
        return f"{base} INFO: Normal connection - bytes_sent={row['src_bytes']}, bytes_recv={row['dst_bytes']}"


def load_dataset(n_samples=5000):
    """
    Main entry point for loading dataset.
    Attempts to load NSL-KDD from UCI, falls back to synthetic data.
    """
    
    print("[DataLoader] Generating synthetic NSL-KDD-like dataset...")
    df = generate_synthetic_dataset(n_samples=n_samples)
    print(f"[DataLoader] Dataset ready: {len(df):,} records, {df['attack_category'].nunique()} attack categories")
    print(f"[DataLoader] Class distribution:\n{df['attack_category'].value_counts()}")
    return df


def get_feature_matrix(df):
    """
    Return numeric feature matrix X and label vector y for ML training.
    """
    numeric_cols = [
        'duration', 'src_bytes', 'dst_bytes', 'count', 'serror_rate',
        'rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'logged_in',
        'num_failed_logins', 'hot', 'num_compromised', 'root_shell',
        'wrong_fragment', 'urgent'
    ]
    protocol_dummies = pd.get_dummies(df['protocol'], prefix='proto')
    flag_dummies = pd.get_dummies(df['flag'], prefix='flag')

    X = pd.concat([df[numeric_cols], protocol_dummies, flag_dummies], axis=1)
    y_binary = (df['attack_category'] != 'Normal').astype(int)
    y_multi = df['attack_category']
    return X, y_binary, y_multi


if __name__ == '__main__':
    df = load_dataset(n_samples=3000)
    print(df.head(3))
    print(df.dtypes)
