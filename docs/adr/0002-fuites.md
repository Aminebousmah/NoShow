# ADR 0002 : traitement des fuites de données

## Contexte
Plusieurs colonnes du jeu public révèlent l'issue ou ne sont connues qu'après l'arrivée. Les garder donne des scores spectaculaires et un modèle inutilisable.

## Options
- **Nettoyage au cas par cas dans le code d'entraînement** : facile à oublier.
- **Liste noire centralisée et garde-fou** : `leakage.py` lève une erreur dès qu'une colonne interdite entre dans la matrice.

## Décision
Liste noire et garde-fou, vérifiés par `tests/test_leakage.py`.

| Colonnes | Raison de l'exclusion |
|---|---|
| `reservation_status`, `reservation_status_date` | encodent directement l'issue |
| `assigned_room_type`, `country` | connues ou finalisées à l'arrivée |
| `booking_changes`, `days_in_waiting_list`, `agent`, `company` | évoluent pendant la vie de la réservation |

## Conséquences
- Le ROC-AUC sur le jeu public reste modeste comparé aux chiffres qui circulent sur ce jeu, souvent obtenus avec ces colonnes.
- Sur le groupe fictif, seules les réservations actives à J-7 entrent dans le modèle, parce que c'est à cette date que la décision se prend.
