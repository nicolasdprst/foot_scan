"""Correction linéaire supervisée des prévisions LSTM en coordonnées image."""
import numpy as np
import pandas as pd


def motion_features(delta, moves):
    scene = np.nan_to_num(np.nanmedian(delta, axis=1))
    features = []
    for k in (3, 8, len(delta)):
        features.extend([moves[:, -k:].mean(1),
                         np.tile(scene[-k:].mean(0), (len(moves), 1))])
    return np.column_stack(features)


def correct_forecast(history, player_indices, lstm_forecast, parameters):
    """Positions normalisées (temps, joueur, xy), prévisions pour player_indices."""
    delta = np.diff(history, axis=0)
    features = motion_features(delta, delta[:, player_indices].transpose(1, 0, 2))
    x = (features - parameters['center']) / parameters['spread']
    raw = np.column_stack([np.ones(len(x)), x]) @ parameters['weights']
    return lstm_forecast + parameters['alpha'] * raw.reshape(lstm_forecast.shape)


def context_windows(points, seq_len, horizon):
    """points[frame, joueur, xy] normalisés, NaN pour un joueur invisible."""
    for anchor in range(seq_len, len(points) - horizon):
        history = points[anchor-seq_len:anchor+1]
        delta = np.diff(history, axis=0)
        future = points[anchor+1:anchor+1+horizon].transpose(1, 0, 2)
        valid = np.isfinite(history).all(axis=(0, 2)) & np.isfinite(future).all(axis=(1, 2))
        if valid.any():
            moves = delta[:, valid].transpose(1, 0, 2)
            yield moves, history[-1, valid], motion_features(delta, moves), future[valid]


def compare_context(positions, scale, predict, seq_len, horizon, baseline_window):
    table = positions.unstack('player_id')
    def split(first, last):
        data = table.reindex(range(first, last+1))
        points = np.stack([data[col].to_numpy() for col in ('x_foot_px', 'y_foot_px')], axis=-1) / scale
        rows = list(context_windows(points, seq_len, horizon))
        moves, last_xy, features, targets = map(np.concatenate, zip(*rows))
        step = np.arange(1, horizon+1)[None, :, None]
        baseline = last_xy[:, None] + moves[:, -baseline_window:].mean(1)[:, None] * step
        original = baseline + predict(moves)
        return features, original, targets, baseline

    x, old, target, _ = split(1, 500)
    center, spread = x.mean(0), x.std(0).clip(1e-8)
    def design(features):
        return np.column_stack([np.ones(len(features)), (features-center)/spread])
    a = design(x)
    weights = np.linalg.solve(a.T @ a + 10*np.eye(a.shape[1]),
                              a.T @ (target-old).reshape(len(x), -1))
    def correction(features):
        return (design(features) @ weights).reshape(-1, horizon, 2)
    def errors(pred, truth):
        return np.linalg.norm((pred-truth)*scale, axis=-1)
    vx, original, truth, _ = split(501, 600)
    alpha = min((0., .25, .5, 1.), key=lambda k: errors(original+k*correction(vx), truth).mean())
    tx, original, truth, baseline = split(601, 750)
    rows = []
    for name, pred in [('Vitesse constante', baseline), ('LSTM', original),
                       ('LSTM + contexte', original + alpha*correction(tx))]:
        err = errors(pred, truth)
        rows.append((name, len(err), err.mean(), err[:, -1].mean()))
    parameters = dict(alpha=alpha, weights=weights, spread=spread, center=center)
    return parameters, pd.DataFrame(rows, columns=['Modèle', 'Fenêtres', 'ADE px', 'FDE px'])
