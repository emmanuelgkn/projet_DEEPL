# Projet de Machine Learning : Reproduction d'un article scientifique

## 🎯 Objectif du projet

L'objectif de ce projet est de choisir un article récent (ou non encore publié) en **Machine Learning** afin d'en reproduire les résultats. Ce travail s'effectue par **groupes de 3 étudiants**.

À l'issue du projet, vous devrez avoir accompli les deux tâches suivantes :

1. **Exécuter le code original** de l'article cible et vérifier si vous parvenez à reproduire les résultats annoncés.
2. **Réimplémenter (une partie de)** l'architecture proposée (ou utilisée) par l'article cible et vérifier si vous obtenez à nouveau les résultats attendus.

---

## 🔍 Où chercher?

* Les soumissions à la conférence **ICLR 2027** étant publiques et généralement accompagnées de leur code sur des dépôts GitHub anonymes, elles constituent un excellent point de départ pour trouver un article.
* Vous pouvez indiquer la composition de votre groupe ainsi que votre choix d'article dans le **tableur dédié** *(vous trouverez la liste des articles de l'année dernière dans le deuxième onglet)*. Nous validerons ensuite votre choix et ajouterons des commentaires si nécessaire.

---

## 📋 Critères d'éligibilité de l'article

Pour que votre sélection soit validée, l'article doit respecter les règles suivantes :

* **Architecture réimplémentable :** L'article doit proposer une architecture que vous êtes en mesure de recoder.
* **Ciblage des expériences :** Il n'est pas attendu de reproduire l'intégralité des résultats de l'article ; vous pouvez cibler une ou plusieurs expériences spécifiques.
* **Lien avec le cours :** Choisissez des expériences qui restent autant que possible dans le cadre du programme du cours (ou qui ne s'en éloignent pas trop).
* **Ajustements possibles :** Selon l'article choisi, nous pourrons ajuster les objectifs ou vous demander de réimplémenter des architectures supplémentaires importées par le code.
* **Code public en PyTorch :** Le code doit être accessible publiquement, écrit en **PyTorch**, et couvrir les expériences ciblées (et non pas uniquement la définition du modèle).
* **Hyperparamètres fournis :** Les configurations et hyperparamètres doivent être disponibles pour les expériences que vous ciblez.
* **Données accessibles :** Les jeux de données utilisés doivent être publics et téléchargeables sans identifiants ni accès restreint.

---

## 💡 Conseils pour bien démarrer

* **Définir vos objectifs :** Prenez le temps de bien comprendre l'article et formulez clairement l'ensemble des affirmations (*claims*) que vous souhaitez vérifier en reproduisant les expériences ciblées avant de commencer.
* **Rigueur statistique :** Utilisez plusieurs graines aléatoires (*seeds* — au moins 3 par configuration) et rapportez vos résultats sous la forme $\text{moyenne} \pm \text{écart-type}$ lorsque cela est possible.
* **Sauvegarde du code :** Clonez le dépôt GitHub dès que possible, au cas où la soumission serait retirée en cours de projet.

---

## 🎓 Évaluation

La notation du projet reposera sur deux livrables :

1. **Le rendu de votre code.**
2. **Une présentation de vos résultats** lors d'une ~~session poster~~ présentation de vos slides organisée à la fin du cours *(prévue a priori pour la mi-février)*.
