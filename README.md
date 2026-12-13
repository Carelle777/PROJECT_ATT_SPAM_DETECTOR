# 📱 AT&T Spam Detector — Détecteur de spams par Deep Learning

Projet du **bloc 4** de la certification Jedha (CDSD) : analyse prédictive de données non structurées (texte) par l'IA.

## 🎯 Le problème
Les clients d'AT&T reçoivent sans cesse des SMS de spam. AT&T les signalait à la main et veut un **détecteur automatique**, qui repère un spam à partir du **seul contenu du SMS**.

## 📊 Les données
- Fichier `spam.csv` fourni par Jedha : 5 572 SMS en anglais, étiquetés « ham » (normal) ou « spam ».
- Après suppression de **403 doublons** : **5 169 SMS**, dont 4 516 normaux et 653 spams (**12,6 % de spams** : les classes sont déséquilibrées).

## 🛠️ Ma démarche
1. **Préparation** : suppression des doublons, découpage **Train 60 % / Validation 20 % / Test 20 %** (stratifié), augmentation des spams **dans le Train seulement**, tokenisation (10 000 mots) et padding (50 mots par SMS).
2. **Modèle Dense** (référence simple) : Embedding + moyenne des mots + couches Dense.
3. **Modèle LSTM** : lit les mots dans l'ordre, avec arrêt automatique (EarlyStopping).
4. **Transfer learning** : modèle pré-entraîné de Google (**NNLM**) + petite tête de décision.
5. **Comparaison** des 3 modèles sur le même jeu de Test, avec une règle métier.
6. **Bonus** : générateur de spams synthétiques, avec mesure de leur qualité.
7. **Explicabilité** : les mots qui font le plus penser à un spam.

## ✅ Résultats (jeu de Test : 1 034 SMS jamais vus)

| Modèle | Accuracy | F1-score (spam) | Vrais SMS bloqués | Spams manqués |
|---|---|---|---|---|
| **Dense (gardé)** | **98,3 %** | **0,927** | **3** | **15** |
| LSTM | 97,6 % | 0,898 | 5 | 20 |
| Transfer learning (NNLM) | 94,1 % | 0,763 | 29 | 32 |

**Modèle gardé : le Dense.** Règle métier : bloquer le SMS d'un proche est plus grave que laisser passer une pub. On choisit donc d'abord le modèle qui bloque le moins de vrais SMS : **3 sur 904 (0,3 %)**, tout en attrapant **88,5 % des spams**.

**Mots-signaux** appris par le modèle : « call », « free », « txt », « reply », « text ».

## 💡 Ce que j'ai appris
- Un modèle plus complexe (LSTM) n'est pas automatiquement meilleur qu'un modèle simple.
- Le transfer learning n'aide que si le modèle pré-entraîné a appris sur des textes proches des nôtres (NNLM a appris sur des articles de presse, pas sur du langage SMS).
- L'Accuracy seule ne suffit pas : il faut regarder les faux positifs.

## ⚠️ Limites
- Peu de données, des SMS anciens et en anglais.
- Les spams changent avec le temps : il faudrait réentraîner le modèle régulièrement.

## ▶️ Lancer le projet
1. Installer les librairies :
   ```
   pip install -r requirements.txt
   ```
2. Télécharger le modèle NNLM de Google (une seule fois), dans le dossier du projet :
   ```
   curl -L -C - --retry 20 -o nnlm.tar.gz "https://tfhub.dev/google/nnlm-en-dim50/2?tf-hub-format=compressed"
   mkdir -p modele_nnlm && tar -xzf nnlm.tar.gz -C modele_nnlm
   ```
3. Ouvrir `AT&T.ipynb` et cliquer sur **Run All**.

## 📁 Contenu du dossier
- `AT&T.ipynb` : le notebook complet (code, graphiques, explications).
- `spam.csv` : les données.
- `requirements.txt` : les librairies nécessaires.

## 👩🏿‍💻 Autrice
Carelle Nouko — projet réalisé dans le cadre de la formation Jedha (Data Science).