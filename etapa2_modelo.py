# Etapa 2 do Projeto CIDA: modelo preditivo das molas pelo método passado em aula.
# Bibliotecas: pandas (leitura da planilha e tabelas), numpy (ln, exponencial e contas), scikit-learn
# (LinearRegression para a regressão e LeaveOneOut/cross_val_predict para a validação) e matplotlib (gráficos).
# Começa pelas retas y = a·x + b (exemplo do quadro e modelo do relatório da etapa 1) e segue o fluxograma do
# quadro (Parte 2, inferencial):
#   1. seleção das variáveis   -> candidatos escolhidos pela análise da etapa 1 e pelo exemplo do professor
#   2. criar o modelo          -> modelo de potência: K = α · h^β · t^γ · n^δ · Ltot^ε
#   3. ajustar o modelo        -> linearização com ln e regressão linear múltipla (scikit-learn)
#   4. validar                 -> R², R² ajustado, erro de validação e identificação por resíduo
# Depois o modelo escolhido é usado para procurar, dentro dos limites do projeto, a mola com K = 0,075 e
# dutilidade A o mais perto possível de 10%.
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from scipy import stats

# ---------------------------------------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------------------------------------
ARQUIVO = "CIDA_Dados_Complementares.xlsx"
# Molas de outros grupos da turma, para diminuir o overfitting (no máximo 3 por grupo). Ficam na mesma planilha,
# nas abas outros_grupos_medidas e outros_grupos_ensaios, só as 6 usadas: 32 e 37 (grupo 1), 52, 34 e 39 (grupo 2)
# e 42 (grupo 3). Antes de entrar no ajuste, elas são previstas pelo modelo feito só com as 17 molas originais.
# As outras molas recebidas ficaram fora da planilha:
# Grupo 2: 76 (L = 10 incompatível com Ltot = 47,82, e rigidez do último ponto 22% abaixo das anteriores), 35 e 77
# (último ponto 24% e 22% abaixo: plastificaram antes de quebrar, como a 56) e 57 (perfil parecido com 105 e 112,
# que já temos).
# Grupo 3: 33: n = 7 (fora dos limites) e C ÷ n incompatível com o h; 59: Ltot (15,41) quase igual a L (15,1),
# geometria impossível; 68: C ÷ n e Ltot − L apontam h diferentes (≈2,9 e ≈2,5) e o ensaio tem só 4 pontos, com o
# último 12% abaixo; 98: C ÷ n e Ltot − L discordam e a rigidez cai 15% ao longo do ensaio; 78 e 88: L (≈52) quase
# igual a Ltot, outra forma de medir L, e a 88 ainda tem C = 250 fora do padrão C ÷ n.
PASTA_SAIDAS = os.path.join("saidas", "etapa2")
IDS_PROFESSOR = [107, 101, 111, 82, 94, 113, 105, 112, 122]

# Mola pedida: K é a base (a altura t é calculada para dar o K exato) e a dutilidade deve chegar o mais perto
# possível de A_ALVO (10% exato não é alcançável, confirmado pelo professor).
# Molas dadas pelo professor para o modelo prever rigidez e dutilidade (medidas de projeto, em mm).
MOLAS_PEDIDAS = {
    'Mola 1': {'h': 2.25, 't': 7.0, 'L': 27.5, 'n': 4, 'Ltot': 45.5, 'C': 123.75},
    'Mola 2': {'h': 1.6, 't': 5.0, 'L': 25.0, 'n': 6, 'Ltot': 39.06, 'C': 132.8},
}
NIVEL_CONFIANCA = 0.95

# Mola escolhida pelo grupo (a que foi produzida). Não é a primeira da busca: a busca põe em primeiro a de maior
# força por grama entre as de dutilidade mais perto de 10% (h 2,2; t 4,51; n 4; Ltot 27,75), mas o grupo ficou com
# outra do mesmo empate de dutilidade: a mola 101 (h 3; n 3; Ltot 39,22; ensaiada: K 0,117 e A 21,5%) com a altura
# reduzida de 5,94 para o mínimo de 4,0 mm e o Ltot levado a 39,8 mm para a rigidez fechar em 0,075. Motivo: fica
# colada numa mola real, e o efeito da altura foi visto direto nos dados (pares 107 × 101 e 42 × 37). Custo: a
# previsão de K, A e força é praticamente a mesma da primeira da busca, mas a massa é cerca de 30% maior.
MOLA_ESCOLHIDA = {'h': 3.0, 't': 4.0, 'L': 15.9, 'n': 3, 'Ltot': 39.8}

K_ALVO = 0.075   #kgf/mm
A_ALVO = 0.10    #fração de C

# Limites de projeto passados pelo professor.
LIMITES = {'h': (1.5, 3.0), 't': (4.0, 10.0), 'L': (6.0, 45.0), 'Ltot': (6.0, 45.0), 'C': (10.0, 200.0), 'n': (3, 5)}

# Espessura usada nos modelos: a nominal (de projeto), pelo achado da etapa 1 (o h medido pelo grupo ficou
# cerca de 0,23 mm acima do de projeto) e porque a mola nova é impressa pelo h de projeto.
USAR_H_NOMINAL = True
# Para as molas de outros grupos, o h nominal é deduzido do mesmo jeito: C ÷ n (cerca de 13,7·h) e Ltot − L
# (cerca de 8·h). Mola 32: 27,3 e 15,9 -> 2,0 mm. Mola 37: 34,4 e 19,5 -> 2,5 mm.
H_NOMINAL = {3.0: [107, 101, 113, 122, 73, 71, 60, 36], 2.5: [37, 52, 39, 42], 2.0: [111, 82, 94, 12, 80, 32], 1.5: [105, 112, 56, 65, 34]}

# Molas que ficam fora de um modelo por motivo já registrado na etapa 1 (não saem dos outros modelos).
EXCLUSOES = {
    'A': {56: "plastificou sem quebrar; o último ponto não é fratura",
          71: "C = 260,1 suspeito (a dutilidade divide por C)", 36: "C = 260,1 suspeito (a dutilidade divide por C)"},
    'forca': {56: "plastificou sem quebrar; o último ponto não é fratura"},
    'm': {94: "massa provavelmente errada (índice de densidade 2x o das outras)"},
    'C': {71: "C = 260,1 suspeito", 36: "C = 260,1 suspeito"},
}
LIMITE_RESIDUO = 2.0  #resíduo padronizado acima de 2 = mola fora do padrão do modelo
EMPATE_ERRO = 0.005   #modelos com erro de validação a menos de 0,5 ponto do melhor contam como empate

# 1. Seleção das variáveis: conjuntos candidatos para cada saída. O exemplo do professor (h, L, m) entra como
# referência. Para K, o conjunto (h, t, n, Ltot) vem da teoria de viga usada na etapa 1. Para A, a esbeltez
# Ltot/h foi a variável mais ligada à dutilidade na etapa 1 (r = +0,80).
CANDIDATOS = {
    'K': [['h', 'L', 'm'], ['h', 't', 'L', 'n'], ['h', 't', 'n', 'Ltot'], ['h', 't', 'L', 'n', 'Ltot'], ['h', 't', 'Ltot']],
    'A': [['h', 'L', 'm'], ['esbeltez'], ['h', 'Ltot'], ['esbeltez', 'n'], ['h', 'n', 'Ltot'], ['h', 't', 'L', 'n', 'Ltot']],
    'forca': [['h', 't', 'Ltot'], ['h', 't', 'n', 'Ltot']],
    'm': [['h', 't', 'n', 'Ltot'], ['h', 't', 'L', 'n', 'Ltot']],
    'C': [['h', 'n']],
}
# Variáveis que o modelo final de cada saída tem de conter. O número de espiras n é uma das entradas do quadro do
# professor e muda de uma mola pedida para outra (a mola 2 tem 6 espiras), então entra em todos os modelos; a
# escolha automática fica restrita aos candidatos que têm n. A tabela de candidatos continua mostrando todos.
VARIAVEIS_OBRIGATORIAS = {'K': ['n'], 'A': ['n'], 'forca': ['n'], 'm': ['n'], 'C': ['n']}
NOMES = {'K': 'Rigidez K (kgf/mm)', 'A': 'Dutilidade A', 'forca': 'Força na falha F (kgf)', 'm': 'Massa m (g)', 'C': 'Comprimento C (mm)'}

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', None)
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
os.makedirs(PASTA_SAIDAS, exist_ok=True)
COR_ORIGEM = {'grupo': '#2a78d6', 'professor': '#eb6834', 'grupo 1': '#2e9e5b', 'grupo 2': '#9b59b6', 'grupo 3': '#c0392b'}

# ---------------------------------------------------------------------------------------------------------
# Entrada de dados (mesmas contas do molas.py): K = média de carga ÷ alongamento; o último ponto do ensaio é a
# falha, de onde saem a força F e o alongamento; dutilidade A = alongamento na falha ÷ C.
# ---------------------------------------------------------------------------------------------------------
dados = pd.read_excel(ARQUIVO, sheet_name="tabela1", usecols="B:I", header=1)
dados = dados.dropna(subset=['h']).astype({'ID': int, 'n': int})
ensaios = pd.read_excel(ARQUIVO, sheet_name="tabela2", usecols="B:D", header=1)
dados['origem'] = np.where(dados['ID'].isin(IDS_PROFESSOR), 'professor', 'grupo')


# Molas dos outros grupos, com os pontos do ensaio de cada uma.
medidas_outros = pd.read_excel(ARQUIVO, sheet_name="outros_grupos_medidas")
ensaios_outros = pd.read_excel(ARQUIVO, sheet_name="outros_grupos_ensaios")
dados = pd.concat([dados, medidas_outros.rename(columns={'grupo': 'origem'})], ignore_index=True)
ensaios = pd.concat([ensaios, ensaios_outros[['ID', 'carga', 'alongamento']]], ignore_index=True)
ORIGINAIS = dados['origem'].isin(['grupo', 'professor'])
ensaios['rigidez_ponto'] = ensaios['carga'] / ensaios['alongamento']
por_mola = ensaios.groupby('ID')
dados['K'] = dados['ID'].map(por_mola['rigidez_ponto'].mean())
dados['forca'] = dados['ID'].map(por_mola['carga'].last())
dados['A'] = dados['ID'].map(por_mola['alongamento'].last()) / dados['C']
dados['h_medido'] = dados['h']
if USAR_H_NOMINAL:
    nominal = {id_mola: valor for valor, ids in H_NOMINAL.items() for id_mola in ids}
    dados['h'] = dados['ID'].map(nominal)
dados['esbeltez'] = dados['Ltot'] / dados['h']
dados['indice_rigidez'] = dados['t'] * dados['h']**3 / (dados['n'] * dados['Ltot']**3)  #índice da etapa 1

# ---------------------------------------------------------------------------------------------------------
# 1. Seleção das variáveis: correlação de Pearson entre o ln de cada variável e o ln da saída. Como o modelo é
# ajustado em ln, é essa correlação que mostra quais variáveis carregam informação (|r| >= 0,70 = forte, mesmo
# limite da etapa 1). Ela orienta a escolha; a decisão final entre os conjuntos é pelo erro de validação.
# ---------------------------------------------------------------------------------------------------------
VARIAVEIS_ESTUDADAS = ['h', 't', 'L', 'n', 'Ltot', 'C', 'm', 'esbeltez']
correlacoes_ln = pd.DataFrame({
    saida: np.log(dados.loc[~dados['ID'].isin(EXCLUSOES.get(saida, {})), VARIAVEIS_ESTUDADAS + [saida]]).corr(method='pearson')[saida].drop(saida)
    for saida in ['K', 'A']})
print("=== 1. Seleção das variáveis: Pearson entre ln(variável) e ln(saída) ===")
print(correlacoes_ln.round(2).to_string())


# ---------------------------------------------------------------------------------------------------------
# 2 e 3. Criar e ajustar o modelo. O modelo de potência y = α · x1^β1 · x2^β2 ... vira uma reta com ln:
#   ln(y) = ln(α) + β1·ln(x1) + β2·ln(x2) + ...
# e a regressão linear múltipla (LinearRegression) encontra ln(α) e os expoentes β.
# 4. Validar: R² e R² ajustado (que desconta o número de variáveis), erro médio de validação (cada mola é
# prevista por um modelo ajustado sem ela, leave-one-out) e resíduo de cada mola: Res = real − modelo, aqui em
# proporção do valor previsto e padronizado (quantos desvios-padrão a mola fica fora do modelo).
# ---------------------------------------------------------------------------------------------------------
def ajustar(tabela, saida, variaveis):
    X, y = np.log(tabela[variaveis]), np.log(tabela[saida])
    regressao = LinearRegression().fit(X, y)
    previsto = np.exp(regressao.predict(X))
    previsto_validacao = np.exp(cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut()))
    r2 = regressao.score(X, y)
    quantidade, variaveis_n = len(tabela), len(variaveis)
    residuo_ln = y - np.log(previsto_validacao)
    return {
        'saida': saida, 'variaveis': variaveis, 'regressao': regressao, 'molas': quantidade,
        'R2': r2, 'R2_ajustado': 1 - (1 - r2) * (quantidade - 1) / (quantidade - variaveis_n - 1),
        'erro_validacao': np.mean(np.abs(previsto_validacao / tabela[saida] - 1)),
        'alfa': np.exp(regressao.intercept_), 'expoentes': dict(zip(variaveis, regressao.coef_)),
        'X': X, 'y': y,
        'residuos': tabela[['ID', 'origem']].assign(real=tabela[saida].to_numpy(), modelo=previsto,
                                                    Res=tabela[saida].to_numpy() - previsto,
                                                    residuo_padronizado=(residuo_ln / residuo_ln.std(ddof=1)).to_numpy()),
    }


def formula(ajuste):
    termos = " · ".join(f"{v}^{b:.2f}" for v, b in ajuste['expoentes'].items())
    return f"{ajuste['saida']} = {ajuste['alfa']:.4g} · {termos}".replace('.', ',')


# ---------------------------------------------------------------------------------------------------------
# Ponto de partida: modelos de reta (sem ln), y = a·x + b. São o primeiro exemplo do quadro (K = a·t + b) e o
# modelo do relatório da etapa 1 (K = a·índice + b). Servem de comparação: o quadro mostra que a reta só
# funciona para uma variável, e o nosso problema depende de várias.
# ---------------------------------------------------------------------------------------------------------
def ajustar_reta(tabela, saida, coluna):
    X, y = tabela[[coluna]], tabela[saida]
    regressao = LinearRegression().fit(X, y)
    previsto_validacao = cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut())
    return {'saida': saida, 'variaveis': f"reta: {coluna}", 'molas': len(tabela), 'R2': regressao.score(X, y),
            'R2_ajustado': np.nan, 'erro_validacao': np.mean(np.abs(previsto_validacao / y - 1)),
            'formula': f"{saida} = {regressao.coef_[0]:.4g} · {coluna} + {regressao.intercept_:.4g}".replace('.', ',')}


retas_df = pd.DataFrame([ajustar_reta(dados, 'K', 't'), ajustar_reta(dados, 'K', 'indice_rigidez')])
print("\n=== Ponto de partida: retas y = a·x + b ===")
print(retas_df.drop(columns=['saida', 'R2_ajustado']).round(3).to_string(index=False))

def selecionar_modelos(base):
    modelos_base, linhas_base = {}, []
    for saida, conjuntos in CANDIDATOS.items():
        tabela = base[~base['ID'].isin(EXCLUSOES.get(saida, {}))].reset_index(drop=True)
        ajustes = [ajustar(tabela, saida, variaveis) for variaveis in conjuntos]
        for ajuste in ajustes:
            linhas_base.append({'saida': saida, 'variaveis': ", ".join(ajuste['variaveis']), 'molas': ajuste['molas'], 'R2': ajuste['R2'],
                                'R2_ajustado': ajuste['R2_ajustado'], 'erro_validacao': ajuste['erro_validacao'], 'formula': formula(ajuste)})
        # Escolha: menor erro de validação. Empate técnico (diferença menor que EMPATE_ERRO) fica com o modelo de
        # menos variáveis (princípio da parcimônia: com poucas molas, cada variável a mais é mais um coeficiente
        # para estimar).
        obrigatorias = VARIAVEIS_OBRIGATORIAS.get(saida, [])
        permitidos = [a for a in ajustes if all(v in a['variaveis'] for v in obrigatorias)] or ajustes
        melhor_erro = min(a['erro_validacao'] for a in permitidos)
        empatados = [a for a in permitidos if a['erro_validacao'] <= melhor_erro + EMPATE_ERRO]
        escolhido = min(empatados, key=lambda a: (len(a['variaveis']), a['erro_validacao']))
        # Identificação por resíduo: mola com resíduo padronizado acima de 2 sai, e o modelo é ajustado de novo.
        fora = escolhido['residuos'].loc[escolhido['residuos']['residuo_padronizado'].abs() > LIMITE_RESIDUO, 'ID'].tolist()
        final = ajustar(tabela[~tabela['ID'].isin(fora)].reset_index(drop=True), saida, escolhido['variaveis']) if fora else escolhido
        modelos_base[saida] = {**final, 'antes': escolhido, 'fora_padrao': fora}
    return modelos_base, linhas_base


def prever_com(modelos_usados, geometria):
    tabela = pd.DataFrame([geometria]) if isinstance(geometria, dict) else geometria.copy()
    tabela['esbeltez'] = tabela['Ltot'] / tabela['h']
    for saida in ['m', 'C', 'K', 'A', 'forca']:
        modelo = modelos_usados[saida]
        tabela[saida] = np.exp(modelo['regressao'].predict(np.log(tabela[modelo['variaveis']])))
    return tabela


# Teste com molas novas: o modelo é escolhido e ajustado só com as 17 molas originais e prevê as molas dos
# outros grupos, que ele nunca viu. Só depois elas entram no ajuste.
if (~ORIGINAIS).any():
    modelos_17, _ = selecionar_modelos(dados[ORIGINAIS])
    novas = dados[~ORIGINAIS]
    previstas = prever_com(modelos_17, novas[['ID', 'h', 't', 'L', 'n', 'Ltot', 'm']])
    teste = novas[['ID', 'origem']].copy()
    for saida in ['K', 'A', 'forca', 'm', 'C']:
        teste[f'{saida}_real'] = novas[saida].to_numpy()
        teste[f'{saida}_previsto'] = previstas[saida].to_numpy()
        teste[f'{saida}_erro'] = teste[f'{saida}_previsto'] / teste[f'{saida}_real'] - 1
    print("\n=== Teste com molas de outros grupos (modelo feito só com as 17 originais) ===")
    print(teste.round(4).to_string(index=False))
    print("Erro médio no teste: " + " | ".join(f"{s_}: {teste[f'{s_}_erro'].abs().mean():.1%} (validação com as 17: {modelos_17[s_]['erro_validacao']:.1%})"
                                             for s_ in ['K', 'A', 'm']))

    # Diagnóstico de overfitting com as molas de terceiros. Overfitting = o modelo acerta as molas que usou no
    # ajuste e erra as que não viu. Compara, para o modelo feito com as 17 originais: o erro dentro do ajuste,
    # o erro deixando cada mola de fora (leave-one-out) e o erro nas molas dos outros grupos, que ele nunca viu.
    # Também calcula o R² (em ln) só nas molas novas. Se o erro nas novas for parecido com o de dentro do ajuste,
    # o modelo aprendeu o comportamento das molas, não decorou os dados.
    def r2_ln(real, previsto):
        real, previsto = np.log(np.asarray(real)), np.log(np.asarray(previsto))
        return 1 - np.sum((real - previsto)**2) / np.sum((real - real.mean())**2)

    diagnostico = []
    for s_ in ['K', 'A', 'm']:
        modelo = modelos_17[s_]
        base = dados[ORIGINAIS & ~dados['ID'].isin(list(EXCLUSOES.get(s_, {})) + modelo['fora_padrao'])]
        previsto_dentro = np.exp(modelo['regressao'].predict(np.log(base[modelo['variaveis']])))
        novas_validas = teste[~teste['ID'].isin(EXCLUSOES.get(s_, {}))]
        diagnostico.append({
            'saida': s_, 'erro_dentro_do_ajuste': np.mean(np.abs(previsto_dentro / base[s_] - 1)),
            'erro_deixando_uma_fora': modelo['erro_validacao'], 'erro_molas_de_terceiros': novas_validas[f'{s_}_erro'].abs().mean(),
            'R2_no_ajuste': modelo['R2'], 'R2_molas_de_terceiros': r2_ln(novas_validas[f'{s_}_real'], novas_validas[f'{s_}_previsto']),
            'molas_de_terceiros': len(novas_validas)})
    diagnostico_df = pd.DataFrame(diagnostico)
    diagnostico_df['razao_erro_terceiros_dentro'] = diagnostico_df['erro_molas_de_terceiros'] / diagnostico_df['erro_dentro_do_ajuste']
    print("\n=== Diagnóstico de overfitting com as molas de terceiros (modelo das 17 originais) ===")
    print(diagnostico_df.round(3).to_string(index=False))
    linha_K = diagnostico_df.set_index('saida').loc['K']
    print(f"K: erro de {linha_K['erro_dentro_do_ajuste']:.1%} nas molas do ajuste e de {linha_K['erro_molas_de_terceiros']:.1%} nas "
          f"{int(linha_K['molas_de_terceiros'])} molas que o modelo nunca viu; R² nelas = {linha_K['R2_molas_de_terceiros']:.3f}. "
          "Erro parecido dentro e fora do ajuste = sem overfitting relevante.")

    # Gráfico: K real × K previsto pelo modelo das 17. Molas do ajuste em cinza; molas de terceiros coloridas por
    # grupo. Se as de terceiros caem sobre a diagonal tanto quanto as do ajuste, o modelo generaliza.
    modelo_K = modelos_17['K']
    previsto_ajuste = np.exp(modelo_K['regressao'].predict(np.log(dados.loc[ORIGINAIS, modelo_K['variaveis']])))
    figura, eixo = plt.subplots(figsize=(6.5, 6))
    eixo.scatter(previsto_ajuste, dados.loc[ORIGINAIS, 'K'], color='#bbbbbb', label='17 molas usadas no ajuste')
    for origem in teste['origem'].unique():
        linhas_origem = teste[teste['origem'] == origem]
        eixo.scatter(linhas_origem['K_previsto'], linhas_origem['K_real'], color=COR_ORIGEM.get(origem, '#333333'), s=60, label=f'Nunca vistas: {origem}')
        for _, linha in linhas_origem.iterrows():
            eixo.annotate(f"{linha['ID']} ({linha['K_erro']:+.0%})".replace('.', ','), (linha['K_previsto'], linha['K_real']), fontsize=8,
                          xytext=(4, -10), textcoords='offset points')
    limites_eixo = [dados['K'].min() * 0.8, dados['K'].max() * 1.2]
    eixo.plot(limites_eixo, limites_eixo, color='#777777', linewidth=1, label='Previsto = real')
    eixo.set(xscale='log', yscale='log', xlim=limites_eixo, ylim=limites_eixo, xlabel='K previsto pelo modelo das 17 molas (kgf/mm)', ylabel='K real (kgf/mm)',
             title=(f"Teste de overfitting\nerro {linha_K['erro_dentro_do_ajuste']:.1%} no ajuste × "
                    f"{linha_K['erro_molas_de_terceiros']:.1%} nas molas nunca vistas").replace('.', ','))
    eixo.legend(frameon=False, fontsize=8)
    figura.tight_layout()
    figura.savefig(os.path.join(PASTA_SAIDAS, 'teste_overfitting_K.png'), dpi=150)
    plt.close(figura)

print("\n=== 1 a 4: modelos de potência candidatos, com todas as molas (escolhido = menor erro de validação entre os que têm n; no empate, o de menos variáveis) ===")
modelos, linhas = selecionar_modelos(dados)
candidatos_df = pd.DataFrame(linhas)
for saida in CANDIDATOS:
    print(f"\n{NOMES[saida]}")
    print(candidatos_df[candidatos_df['saida'] == saida].drop(columns='saida').sort_values('erro_validacao').round(3).to_string(index=False))

print("\n=== Modelos finais ===")
for saida, modelo in modelos.items():
    print(f"\n{NOMES[saida]}: {formula(modelo)}")
    print(f"  R² = {modelo['R2']:.3f} | R² ajustado = {modelo['R2_ajustado']:.3f} | erro médio de validação = {modelo['erro_validacao']:.1%} | {modelo['molas']} molas")
    if modelo['fora_padrao']:
        print(f"  identificação por resíduo: sai(em) {modelo['fora_padrao']}; antes R² = {modelo['antes']['R2']:.3f} e erro = {modelo['antes']['erro_validacao']:.1%}")

if (~ORIGINAIS).any():
    print("\n=== Antes × depois de juntar as molas dos outros grupos ===")
    comparacao = pd.DataFrame([{'saida': s_, 'molas_antes': modelos_17[s_]['molas'], 'molas_depois': modelos[s_]['molas'],
                                'R2_antes': modelos_17[s_]['R2'], 'R2_depois': modelos[s_]['R2'],
                                'erro_validacao_antes': modelos_17[s_]['erro_validacao'], 'erro_validacao_depois': modelos[s_]['erro_validacao'],
                                'formula_antes': formula(modelos_17[s_]), 'formula_depois': formula(modelos[s_])} for s_ in modelos])
    print(comparacao.round(3).to_string(index=False))

# Forma linearizada (a que a regressão realmente ajusta) e a volta para a potência: α = e^(ln α).
print("\n=== Forma linearizada dos modelos finais (ln y = ln α + Σ β·ln x) ===")
for saida, modelo in modelos.items():
    termos = " ".join(f"{'+' if b >= 0 else '−'} {abs(b):.3f}·ln({v})" for v, b in modelo['expoentes'].items())
    print(f"ln({saida}) = {modelo['regressao'].intercept_:.3f} {termos}".replace('.', ','))
    print(f"   α = e^({modelo['regressao'].intercept_:.3f}) = {modelo['alfa']:.4g}  ->  {formula(modelo)}".replace('.', ','))


# Conta passo a passo de uma previsão: soma os termos em ln e volta com a exponencial.
def conta_passo_a_passo(saida, linha):
    modelo = modelos[saida]
    termos = {v: b * np.log(linha[v]) for v, b in modelo['expoentes'].items()}
    soma = modelo['regressao'].intercept_ + sum(termos.values())
    partes = " ".join(f"{'+' if valor >= 0 else '−'} {abs(valor):.3f}" for valor in termos.values())
    print(f"  ln({saida}) = {modelo['regressao'].intercept_:.3f} {partes} = {soma:.3f}  ->  {saida} = e^({soma:.3f}) = {np.exp(soma):.4f}".replace('.', ','))
    return np.exp(soma)


print("\n=== Exemplo de cálculo: mola 107 ===")
mola_107 = dados.set_index('ID').loc[107]
for saida in ['K', 'A']:
    previsto = conta_passo_a_passo(saida, mola_107)
    print(f"  medido: {mola_107[saida]:.4f}  (diferença de {previsto / mola_107[saida] - 1:+.1%})".replace('.', ','))

# Conferência direta nos dados: 107 e 101 têm o mesmo desenho e só mudam a altura t. Se K for proporcional a t
# (expoente perto de 1) e A não depender de t, a razão de K tem que ser a razão de t e A tem que ficar parecido.
par = dados.set_index('ID').loc[[107, 101], ['h', 't', 'n', 'L', 'Ltot', 'K', 'A']]
print("\n=== Conferência: molas 107 e 101 (mesmo desenho, altura diferente) ===")
print(par.round(4).to_string())
print(f"  razão de t = {par.loc[107, 't'] / par.loc[101, 't']:.2f} | razão de K = {par.loc[107, 'K'] / par.loc[101, 'K']:.2f} | A: {par.loc[107, 'A']:.1%} e {par.loc[101, 'A']:.1%}")

print("\n=== Resíduo de cada mola no modelo de K (Res = K real − K modelo) ===")
print(modelos['K']['antes']['residuos'].round(4).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------
# Previsão: recebe a geometria e devolve K, A, F, m e C pelos modelos finais.
# ---------------------------------------------------------------------------------------------------------
def prever(geometria):
    return prever_com(modelos, geometria)


# ---------------------------------------------------------------------------------------------------------
# Busca da mola dentro dos limites. Varre h, n e Ltot; calcula t para dar K = 0,075; tira L de Ltot pela regra
# observada nas 17 molas (Ltot − L ≈ 8·h: as duas curvas das pontas do braço); descarta o que sai dos limites e
# ordena pela distância de A até 10%. No empate (diferença de A menor que meio ponto), fica a de maior força
# por grama de massa.
# ---------------------------------------------------------------------------------------------------------
CURVAS_POR_H = ((dados['Ltot'] - dados['L']) / dados['h']).median()
grade = pd.MultiIndex.from_product([
    np.round(np.arange(LIMITES['h'][0], LIMITES['h'][1] + 1e-9, 0.1), 2),
    np.arange(LIMITES['n'][0], LIMITES['n'][1] + 1),
    np.round(np.arange(LIMITES['Ltot'][0], LIMITES['Ltot'][1] + 1e-9, 0.25), 2),
], names=['h', 'n', 'Ltot']).to_frame(index=False)
grade['L'] = grade['Ltot'] - CURVAS_POR_H * grade['h']
grade['t'] = np.mean(LIMITES['t'])
for _ in range(5):  #K é quase proporcional a t; poucas correções já dão o K exato
    grade['t'] = grade['t'] * K_ALVO / prever(grade)['K']
candidatas = prever(grade)
dentro = candidatas['t'].between(*LIMITES['t']) & candidatas['L'].between(*LIMITES['L']) & candidatas['C'].between(*LIMITES['C'])
# Além dos limites do professor, cada variável dos modelos fica dentro do que as 17 molas cobriram: fora disso o
# modelo estaria extrapolando, e a previsão não tem como ser defendida pelos dados.
for variavel in ['h', 't', 'n', 'L', 'Ltot', 'esbeltez']:
    dentro &= candidatas[variavel].between(dados[variavel].min(), dados[variavel].max())
aprovadas = candidatas[dentro].copy()
aprovadas['forca_por_massa'] = aprovadas['forca'] / aprovadas['m']
aprovadas['faixa_A'] = ((aprovadas['A'] - A_ALVO).abs() / 0.005).round()
aprovadas = aprovadas.sort_values(['faixa_A', 'forca_por_massa'], ascending=[True, False])

print(f"\n=== Busca dentro dos limites do professor e da faixa ensaiada: {len(grade)} geometrias, {len(aprovadas)} com K = {K_ALVO} e tudo nos limites ===")
print(f"Dutilidade prevista: de {aprovadas['A'].min():.1%} a {aprovadas['A'].max():.1%} | ensaiada: de {dados['A'].min():.1%} a {dados['A'].max():.1%}")
colunas = ['h', 't', 'n', 'L', 'Ltot', 'C', 'K', 'A', 'forca', 'm', 'forca_por_massa', 'esbeltez']
print(aprovadas[colunas].head(10).round(3).to_string(index=False))
melhor = aprovadas.iloc[0]
print("\nMola sugerida pela busca (a primeira da lista):")
print("  geometria: " + ", ".join(f"{v} = {melhor[v]:.2f}" for v in ['h', 't', 'n', 'L', 'Ltot']) + " (mm)")
for saida in ['K', 'A', 'forca', 'm', 'C']:
    print(f"  {NOMES[saida]:26s} previsto {melhor[saida]:.4g}  (erro médio de validação: ±{modelos[saida]['erro_validacao']:.0%})")
print("\nConta passo a passo da mola sugerida pela busca:")
for saida in ['K', 'A']:
    conta_passo_a_passo(saida, melhor)
aprovadas.to_csv(os.path.join(PASTA_SAIDAS, 'molas_aprovadas.csv'), index=False, decimal=',', sep=';')

# ---------------------------------------------------------------------------------------------------------
# Gráficos e planilha de resultados
# ---------------------------------------------------------------------------------------------------------
figura, eixos = plt.subplots(1, 2, figsize=(12, 5.5))
for eixo, saida in zip(eixos, ['K', 'A']):
    modelo = modelos[saida]
    tabela = dados[~dados['ID'].isin(EXCLUSOES.get(saida, {}))].copy()
    tabela['modelo'] = np.exp(modelo['regressao'].predict(np.log(tabela[modelo['variaveis']])))
    for origem, cor in COR_ORIGEM.items():
        linhas_origem = tabela[(tabela['origem'] == origem) & ~tabela['ID'].isin(modelo['fora_padrao'])]
        if linhas_origem.empty:
            continue
        eixo.scatter(linhas_origem['modelo'], linhas_origem[saida], color=cor, label=f'Molas: {origem}')
    fora = tabela[tabela['ID'].isin(modelo['fora_padrao'])]
    if not fora.empty:
        eixo.scatter(fora['modelo'], fora[saida], marker='x', color='#999999', s=50, label='Fora pelo resíduo')
    limites_eixo = [min(tabela['modelo'].min(), tabela[saida].min()) * 0.8, max(tabela['modelo'].max(), tabela[saida].max()) * 1.2]
    eixo.plot(limites_eixo, limites_eixo, color='#777777', linewidth=1, label='Modelo = real')
    for _, linha in tabela.iterrows():
        eixo.annotate(str(linha['ID']), (linha['modelo'], linha[saida]), fontsize=7, xytext=(3, 3), textcoords='offset points')
    eixo.set(xscale='log', yscale='log', xlim=limites_eixo, ylim=limites_eixo, xlabel=f'{NOMES[saida]} pelo modelo', ylabel=f'{NOMES[saida]} real',
             title=f"{formula(modelo)}\nR² = {modelo['R2']:.3f}".replace('.', ','))
    eixo.legend(frameon=False, fontsize=8)
figura.tight_layout()
figura.savefig(os.path.join(PASTA_SAIDAS, 'modelos_K_A.png'), dpi=150)
plt.close(figura)

# Comparação de todos os modelos de K testados (retas e potências) pelo erro ao prever mola fora do ajuste.
comparacao_K = pd.concat([retas_df, candidatos_df[candidatos_df['saida'] == 'K']]).sort_values('erro_validacao', ascending=False)
figura, eixo = plt.subplots(figsize=(8, 4))
cores = ['#eb6834' if 'reta' in v else ('#2a78d6' if v == ", ".join(modelos['K']['variaveis']) else '#9bbce6') for v in comparacao_K['variaveis']]
eixo.barh(comparacao_K['variaveis'], comparacao_K['erro_validacao'] * 100, color=cores)
for posicao, (erro, r2) in enumerate(zip(comparacao_K['erro_validacao'], comparacao_K['R2'])):
    eixo.annotate(f"{erro:.1%}  (R² {r2:.3f})".replace('.', ','), (erro * 100, posicao), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
eixo.set(xlabel='Erro médio ao prever mola fora do ajuste (%)', title='Modelos de K testados (laranja = reta; azul forte = escolhido)')
eixo.set_xlim(0, comparacao_K['erro_validacao'].max() * 130)
figura.tight_layout()
figura.savefig(os.path.join(PASTA_SAIDAS, 'comparacao_modelos_K.png'), dpi=150)
plt.close(figura)

with pd.ExcelWriter(os.path.join(PASTA_SAIDAS, 'etapa2_resultados.xlsx')) as planilha:
    correlacoes_ln.to_excel(planilha, sheet_name='pearson_ln')
    retas_df.to_excel(planilha, sheet_name='retas', index=False)
    candidatos_df.to_excel(planilha, sheet_name='candidatos', index=False)
    for saida, modelo in modelos.items():
        modelo['antes']['residuos'].to_excel(planilha, sheet_name=f'residuos_{saida}', index=False)
    aprovadas.head(500).to_excel(planilha, sheet_name='molas_aprovadas', index=False)

# ---------------------------------------------------------------------------------------------------------
# Previsão das molas pedidas pelo professor. Para cada mola: K, A, força e massa pelos modelos finais, com o
# intervalo de previsão de 95% (faixa onde deve cair o valor medido de uma mola nova, calculada na escala ln pela
# fórmula da regressão: s² · (1 + x0ᵀ(XᵀX)⁻¹x0), com o t de Student). A dutilidade também é calculada pelo C
# dado: A = (A do modelo × C típico) ÷ C dado, porque A é o alongamento dividido pelo comprimento da própria mola.
# Cada variável é conferida contra a faixa das molas ensaiadas; fora dela, a previsão é extrapolação.
# ---------------------------------------------------------------------------------------------------------
def intervalo_previsao(modelo, linha):
    X1 = np.column_stack([np.ones(len(modelo['X'])), modelo['X']])
    x0 = np.concatenate([[1.0], np.log([linha[v] for v in modelo['variaveis']])])
    residuos = modelo['y'] - modelo['regressao'].predict(modelo['X'])
    graus = len(X1) - X1.shape[1]
    variancia = np.sum(residuos**2) / graus
    erro_padrao = np.sqrt(variancia * (1 + x0 @ np.linalg.inv(X1.T @ X1) @ x0))
    centro = modelo['regressao'].intercept_ + modelo['regressao'].coef_ @ x0[1:]
    t_critico = stats.t.ppf(0.5 + NIVEL_CONFIANCA / 2, graus)
    return np.exp(centro), np.exp(centro - t_critico * erro_padrao), np.exp(centro + t_critico * erro_padrao)


print("\n=== Previsão das molas pedidas pelo professor ===")
faixas_ensaiadas = dados[['h', 't', 'L', 'n', 'Ltot', 'C', 'esbeltez']].agg(['min', 'max'])
linhas_pedidas = []
for nome, medidas in MOLAS_PEDIDAS.items():
    linha = {**medidas, 'esbeltez': medidas['Ltot'] / medidas['h']}
    fora_da_faixa = [f"{v} = {linha[v]:g} (ensaiado: {faixas_ensaiadas.loc['min', v]:g} a {faixas_ensaiadas.loc['max', v]:g})"
                     for v in faixas_ensaiadas.columns if not faixas_ensaiadas.loc['min', v] <= linha[v] <= faixas_ensaiadas.loc['max', v]]
    print(f"\n{nome}: " + ", ".join(f"{v} = {medidas[v]:g}" for v in medidas))
    for saida in ['K', 'A', 'forca', 'm', 'C']:
        previsto, minimo, maximo = intervalo_previsao(modelos[saida], linha)
        linha[f'{saida}_previsto'], linha[f'{saida}_min'], linha[f'{saida}_max'] = previsto, minimo, maximo
        print(f"  {NOMES[saida]:26s} {previsto:.4g}   (95%: {minimo:.4g} a {maximo:.4g}; erro médio de validação ±{modelos[saida]['erro_validacao']:.0%})")
    linha['A_pelo_C_dado'] = linha['A_previsto'] * linha['C_previsto'] / medidas['C']
    print(f"  Dutilidade com o C dado   {linha['A_pelo_C_dado']:.4g}   (alongamento na falha previsto ÷ C = {medidas['C']:g} mm)")
    conta_passo_a_passo('K', linha)
    conta_passo_a_passo('A', linha)
    print("  Fora da faixa ensaiada: " + ("; ".join(fora_da_faixa) + " -> extrapolação" if fora_da_faixa else "nada, previsão dentro da faixa"))
    linhas_pedidas.append({'mola': nome, **linha, 'fora_da_faixa': "; ".join(fora_da_faixa)})
pd.DataFrame(linhas_pedidas).to_csv(os.path.join(PASTA_SAIDAS, 'molas_pedidas_previsao.csv'), index=False, decimal=',', sep=';')

# Mola escolhida pelo grupo: previsão com intervalo de 95% e posição que ela teria na lista da busca.
escolhida = {**MOLA_ESCOLHIDA, 'esbeltez': MOLA_ESCOLHIDA['Ltot'] / MOLA_ESCOLHIDA['h']}
print("\n=== Mola escolhida pelo grupo (produzida) ===")
print("  geometria: " + ", ".join(f"{v} = {MOLA_ESCOLHIDA[v]:g}" for v in MOLA_ESCOLHIDA) + " (mm)")
for saida in ['K', 'A', 'forca', 'm', 'C']:
    previsto, minimo, maximo = intervalo_previsao(modelos[saida], escolhida)
    escolhida[saida] = previsto
    print(f"  {NOMES[saida]:26s} {previsto:.4g}   (95%: {minimo:.4g} a {maximo:.4g})")
faixa_escolhida = round(abs(escolhida['A'] - A_ALVO) / 0.005)
posicao = 1 + ((aprovadas['faixa_A'] < faixa_escolhida) |
               ((aprovadas['faixa_A'] == faixa_escolhida) & (aprovadas['forca_por_massa'] > escolhida['forca'] / escolhida['m']))).sum()
print(f"  Na lista da busca ela ficaria em {posicao}º lugar: mesma faixa de dutilidade da primeira, desempate por força ÷ massa.")
print(f"  Diferença para a primeira da busca: massa {escolhida['m'] / melhor['m'] - 1:+.0%}, força {escolhida['forca'] / melhor['forca'] - 1:+.0%}, "
      f"dutilidade {escolhida['A'] - melhor['A']:+.1%} (pontos)")
conta_passo_a_passo('K', escolhida)
conta_passo_a_passo('A', escolhida)

# Mola indicada pelo modelo (primeira da busca), com intervalo de 95%, para comparar com a entregue (Tabela 8).
indicada = {v: melhor[v] for v in ['h', 't', 'L', 'n', 'Ltot']}
indicada['esbeltez'] = indicada['Ltot'] / indicada['h']
print("\n=== Mola indicada pelo modelo (primeira da busca) ===")
print("  geometria: " + ", ".join(f"{v} = {indicada[v]:.2f}" for v in ['h', 't', 'n', 'L', 'Ltot']) + " (mm)")
for saida in ['K', 'A', 'forca', 'm', 'C']:
    previsto, minimo, maximo = intervalo_previsao(modelos[saida], indicada)
    print(f"  {NOMES[saida]:26s} {previsto:.4g}   (95%: {minimo:.4g} a {maximo:.4g})")

# Por que 10% de dutilidade não é alcançável: esbeltez que o modelo de A pede para 10%, menor esbeltez que o
# desenho permite (L mínimo e Ltot = L + curvas) e menor dutilidade com K = 0,075 só nos limites do professor.
print("\n=== Por que 10% de dutilidade não é alcançável ===")
modelo_A = modelos['A']
coef_A = dict(zip(modelo_A['variaveis'], modelo_A['regressao'].coef_))
if set(coef_A) == {'esbeltez', 'n'}:
    for n_ in range(LIMITES['n'][0], LIMITES['n'][1] + 1):
        esbeltez_10 = np.exp((np.log(A_ALVO) - modelo_A['regressao'].intercept_ - coef_A['n'] * np.log(n_)) / coef_A['esbeltez'])
        print(f"  Para A = {A_ALVO:.0%} com n = {n_}, o modelo pede esbeltez de {esbeltez_10:.1f}")
h_max = LIMITES['h'][1]
print(f"  Menor esbeltez que o desenho permite (L >= {LIMITES['L'][0]:g} mm, Ltot = L + {CURVAS_POR_H:.2f}·h, h = {h_max:g} mm): "
      f"{(LIMITES['L'][0] + CURVAS_POR_H * h_max) / h_max:.1f}")
so_limites = candidatas['t'].between(*LIMITES['t']) & candidatas['L'].between(*LIMITES['L']) & candidatas['C'].between(*LIMITES['C'])
menor_A = candidatas[so_limites].sort_values('A').iloc[0]
print(f"  Menor dutilidade com K = {K_ALVO} só nos limites do professor (sem exigir a faixa ensaiada): {menor_A['A']:.1%} "
      f"(h = {menor_A['h']:g}, t = {menor_A['t']:.2f}, n = {menor_A['n']:g}, Ltot = {menor_A['Ltot']:g}, esbeltez = {menor_A['esbeltez']:.1f})")
print(f"  Com a faixa ensaiada (busca usada): {aprovadas['A'].min():.1%}")

# Rigidez calculada de dois jeitos em todas as molas: média de carga ÷ alongamento (principal) e reta pela origem.
reta_origem = ensaios.groupby('ID').apply(lambda e: (e['carga'] @ e['alongamento']) / (e['alongamento'] @ e['alongamento']))
dif_formas = (reta_origem / dados.set_index('ID')['K'] - 1).abs()
print(f"\n=== Rigidez por média × reta pela origem: maior diferença nas 23 molas = {dif_formas.max():.1%} (mola {dif_formas.idxmax()}) ===")

# Teste com mais variáveis: modelo das 17 originais com 7 variáveis, previsto nas 6 molas novas.
for variaveis in [['h', 't', 'n', 'Ltot'], ['h', 't', 'L', 'n', 'Ltot', 'C', 'm']]:
    X17 = np.log(dados[ORIGINAIS][variaveis]); regressao = LinearRegression().fit(X17, np.log(dados[ORIGINAIS]['K']))
    previsto_novas = np.exp(regressao.predict(np.log(dados[~ORIGINAIS][variaveis])))
    print(f"  {len(variaveis)} variáveis ({', '.join(variaveis)}): R² no ajuste = {regressao.score(X17, np.log(dados[ORIGINAIS]['K'])):.4f} | "
          f"erro nas 6 novas = {np.mean(np.abs(previsto_novas / dados[~ORIGINAIS]['K'].to_numpy() - 1)):.1%}")

# Ensaio da mola entregue (seção 4.6). O último ponto é a plastificação; o ensaio seguiu até 3,5 kgf sem alongamento
# registrado, então a dutilidade aqui é um limite inferior da dutilidade na ruptura.
ENSAIO_ENTREGUE = pd.DataFrame({'carga': [0.250, 0.400, 0.600, 0.850, 2.135], 'alongamento': [3.71, 5.75, 8.33, 11.78, 26.57]})
MEDIDAS_ENTREGUE = {'C': 123.03, 'm': 5.9}
K_entregue = (ENSAIO_ENTREGUE['carga'] / ENSAIO_ENTREGUE['alongamento']).mean()
K_entregue_reta = (ENSAIO_ENTREGUE['carga'] @ ENSAIO_ENTREGUE['alongamento']) / (ENSAIO_ENTREGUE['alongamento'] @ ENSAIO_ENTREGUE['alongamento'])
medido_entregue = {'K': K_entregue, 'A': ENSAIO_ENTREGUE['alongamento'].iloc[-1] / MEDIDAS_ENTREGUE['C'],
                   'forca': ENSAIO_ENTREGUE['carga'].iloc[-1], 'm': MEDIDAS_ENTREGUE['m'], 'C': MEDIDAS_ENTREGUE['C']}
print("\n=== Ensaio da mola entregue: medido × previsto ===")
for saida, medido in medido_entregue.items():
    previsto, minimo, maximo = intervalo_previsao(modelos[saida], escolhida)
    print(f"  {NOMES[saida]:26s} medido {medido:.4g} | previsto {previsto:.4g} (95%: {minimo:.4g} a {maximo:.4g}) | diferença {medido / previsto - 1:+.1%}")
print(f"  Rigidez pela reta pela origem: {K_entregue_reta:.4f} ({K_entregue_reta / escolhida['K'] - 1:+.1%} do previsto; "
      f"{K_entregue_reta / K_entregue - 1:+.1%} em relação à média) | alvo do professor: K = {K_ALVO}, A = {A_ALVO:.0%}")
como_impressa = {**MOLA_ESCOLHIDA, 't': 4.11, 'L': 15.98, 'Ltot': 39.7}  # altura e largura medidas na mola entregue
como_impressa['esbeltez'] = como_impressa['Ltot'] / como_impressa['h']
K_impressa, K_impressa_min, K_impressa_max = intervalo_previsao(modelos['K'], como_impressa)
print(f"  Com a altura e a largura medidas (t = 4,11; Ltot = 39,7): K previsto {K_impressa:.4f} (95%: {K_impressa_min:.4f} a {K_impressa_max:.4f}) | "
      f"diferença {K_entregue / K_impressa - 1:+.1%}")

# Ensaio das molas 1 e 2 feito pelo professor (seção 4.7).
RESULTADOS_PROFESSOR = {'Mola 1': {'K': 0.0281, 'A': 0.5157}, 'Mola 2': {'K': 0.0087, 'A': 0.6055}}
print("\n=== Molas 1 e 2: medido pelo professor × previsto ===")
erros_novas = {'K': [medido_entregue['K'] / escolhida['K'] - 1], 'A': [medido_entregue['A'] / escolhida['A'] - 1]}
for nome, medidas in MOLAS_PEDIDAS.items():
    linha = {**medidas, 'esbeltez': medidas['Ltot'] / medidas['h']}
    for saida in ['K', 'A']:
        previsto, minimo, maximo = intervalo_previsao(modelos[saida], linha)
        medido = RESULTADOS_PROFESSOR[nome][saida]
        erros_novas[saida].append(medido / previsto - 1)
        print(f"  {nome} {NOMES[saida]:26s} medido {medido:.4g} | previsto {previsto:.4g} (95%: {minimo:.4g} a {maximo:.4g}) | diferença {medido / previsto - 1:+.1%}")
print("  Erro médio nas 3 molas ensaiadas depois do ajuste: " + " | ".join(f"{s}: {np.mean(np.abs(e)):.1%}" for s, e in erros_novas.items()))

# Intervalo de confiança de 95% dos expoentes dos modelos finais de rigidez e dutilidade (seção 4.4): erro padrão de
# cada coeficiente pela fórmula da regressão, s² · diag((XᵀX)⁻¹), com o t de Student.
print("\n=== Intervalo de confiança de 95% dos expoentes (modelos finais) ===")
for saida in ['K', 'A']:
    modelo = modelos[saida]
    X1 = np.column_stack([np.ones(len(modelo['X'])), modelo['X']])
    residuos = modelo['y'] - modelo['regressao'].predict(modelo['X'])
    graus = len(X1) - X1.shape[1]
    erro_padrao = np.sqrt(np.sum(residuos**2) / graus * np.diag(np.linalg.inv(X1.T @ X1)))[1:]
    t_critico = stats.t.ppf(0.5 + NIVEL_CONFIANCA / 2, graus)
    for variavel, expoente, ep in zip(modelo['variaveis'], modelo['regressao'].coef_, erro_padrao):
        print(f"  {NOMES[saida]:26s} {variavel:9s} {expoente:+.3f}   (95%: {expoente - t_critico * ep:+.2f} a {expoente + t_critico * ep:+.2f})")

# Uso interativo: python etapa2_modelo.py --prever
if '--prever' in sys.argv:
    print("\nDigite a geometria da mola (mm). Enter vazio para sair.")
    while (entrada := input("h t L n Ltot: ").strip()):
        h, t, L, n, Ltot = map(float, entrada.replace(',', '.').split())
        previsao = prever({'h': h, 't': t, 'L': L, 'n': n, 'Ltot': Ltot, 'm': np.nan}).iloc[0]
        print(f"  K = {previsao['K']:.4f} kgf/mm | A = {previsao['A']:.1%} | F = {previsao['forca']:.2f} kgf | m = {previsao['m']:.2f} g | C = {previsao['C']:.1f} mm")
