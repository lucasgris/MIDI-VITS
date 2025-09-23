import os
import argparse
from tqdm import tqdm
from random import shuffle


def find_audio_midi_pairs(source_dir):
    """
    Encontra pares de arquivos WAV e MIDI no diretório fonte.
    Retorna lista de dicionários com informações dos pares encontrados.
    """
    pairs = []
    
    # Procura por arquivos WAV
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.endswith('.wav'):
                wav_path = os.path.join(root, file)
                wav_basename = os.path.splitext(file)[0]
                
                # Procura pelo arquivo MIDI correspondente
                # Tenta várias extensões possíveis
                midi_extensions = ['.mid', '.midi']
                midi_path = None
                
                for ext in midi_extensions:
                    potential_midi = os.path.join(root, wav_basename + ext)
                    if os.path.exists(potential_midi):
                        midi_path = potential_midi
                        break
                
                # Se encontrou o par, adiciona à lista
                if midi_path:
                    pairs.append({
                        # 'wav': os.path.relpath(wav_path, source_dir),
                        'wav': os.path.abspath(wav_path),
                        # 'midi': os.path.relpath(midi_path, source_dir),
                        'midi': os.path.abspath(midi_path),
                        'basename': wav_basename
                    })
                else:
                    print(f"Aviso: Arquivo MIDI não encontrado para {wav_path}")
    
    return pairs


def split_data(pairs, train_ratio=0.98, val_ratio=0.01, test_ratio=0.01):
    """
    Divide os pares em conjuntos de treinamento, validação e teste.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "As proporções devem somar 1.0"
    
    shuffle(pairs)
    total = len(pairs)
    
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_pairs = pairs[:train_end]
    val_pairs = pairs[train_end:val_end]
    test_pairs = pairs[val_end:]
    
    return train_pairs, val_pairs, test_pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess file lists for MIDI-VITS training")
    parser.add_argument("--train_list", type=str, default="./filelists/train.txt", 
                       help="path to train list output file")
    parser.add_argument("--val_list", type=str, default="./filelists/val.txt", 
                       help="path to validation list output file")
    parser.add_argument("--test_list", type=str, default="./filelists/test.txt", 
                       help="path to test list output file")
    parser.add_argument("--source_dir", type=str, required=True, 
                       help="path to source directory containing WAV and MIDI files")
    parser.add_argument("--train_ratio", type=float, default=0.8, 
                       help="proportion of data for training (default: 0.8)")
    parser.add_argument("--val_ratio", type=float, default=0.1, 
                       help="proportion of data for validation (default: 0.1)")
    parser.add_argument("--test_ratio", type=float, default=0.1, 
                       help="proportion of data for testing (default: 0.1)")
    parser.add_argument("--format", type=str, choices=['simple', 'full'], default='simple',
                       help="output format: 'simple' (audiopath|style) or 'full' (WAV|MIDI paths)")
    parser.add_argument("--default_style", type=str, default="default",
                       help="default style name to use for all entries (default: 'default')")
    
    args = parser.parse_args()
    
    # Verifica se o diretório fonte existe
    if not os.path.exists(args.source_dir):
        print(f"Erro: Diretório fonte não encontrado: {args.source_dir}")
        exit(1)
    
    # Cria diretório de filelists se não existir
    os.makedirs(os.path.dirname(args.train_list), exist_ok=True)
    os.makedirs(os.path.dirname(args.val_list), exist_ok=True)
    os.makedirs(os.path.dirname(args.test_list), exist_ok=True)
    
    print(f"Procurando pares WAV/MIDI em: {args.source_dir}")
    
    # Encontra pares de arquivos WAV/MIDI
    pairs = find_audio_midi_pairs(args.source_dir)
    
    if not pairs:
        print("Erro: Nenhum par WAV/MIDI encontrado!")
        exit(1)
    
    print(f"Encontrados {len(pairs)} pares WAV/MIDI")
    
    # Divide os dados
    train_pairs, val_pairs, test_pairs = split_data(
        pairs, args.train_ratio, args.val_ratio, args.test_ratio
    )
    
    print(f"Divisão dos dados:")
    print(f"  Treinamento: {len(train_pairs)} arquivos ({len(train_pairs)/len(pairs)*100:.1f}%)")
    print(f"  Validação: {len(val_pairs)} arquivos ({len(val_pairs)/len(pairs)*100:.1f}%)")
    print(f"  Teste: {len(test_pairs)} arquivos ({len(test_pairs)/len(pairs)*100:.1f}%)")
    
    # Escreve arquivo de treinamento
    print(f"Escrevendo {args.train_list}")
    with open(args.train_list, "w", encoding='utf-8') as f:
        for pair in tqdm(train_pairs, desc="Train"):
            if args.format == 'simple':
                f.write(f"{pair['wav']}|{args.default_style}\n")
            else:  # full format
                f.write(f"{pair['wav']}|{pair['midi']}\n")
    
    # Escreve arquivo de validação
    print(f"Escrevendo {args.val_list}")
    with open(args.val_list, "w", encoding='utf-8') as f:
        for pair in tqdm(val_pairs, desc="Validation"):
            if args.format == 'simple':
                f.write(f"{pair['wav']}|{args.default_style}\n")
            else:  # full format
                f.write(f"{pair['wav']}|{pair['midi']}\n")
    
    # Escreve arquivo de teste
    print(f"Escrevendo {args.test_list}")
    with open(args.test_list, "w", encoding='utf-8') as f:
        for pair in tqdm(test_pairs, desc="Test"):
            if args.format == 'simple':
                f.write(f"{pair['wav']}|{args.default_style}\n")
            else:  # full format
                f.write(f"{pair['wav']}|{pair['midi']}\n")
    
    print("Processamento concluído!")
    print(f"\nResumo dos arquivos gerados:")
    print(f"  {args.train_list}: {len(train_pairs)} amostras")
    print(f"  {args.val_list}: {len(val_pairs)} amostras")
    print(f"  {args.test_list}: {len(test_pairs)} amostras")
            