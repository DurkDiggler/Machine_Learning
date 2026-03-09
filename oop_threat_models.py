# ============================================
# Topic: OOP & ML Architecture
# Date: 2025-02-27
# ============================================

from abc import ABC, abstractmethod
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score)
import joblib
import json
from datetime import datetime

# ── SECTION 1: ThreatEvent ───────────────────

class ThreatEvent:
    """Represents a single security event."""

    event_count = 0

    def __init__(self, ip, port, duration, failed_logins, packet_size=512):
        self.ip            = ip
        self.port          = port
        self.duration      = duration
        self.failed_logins = failed_logins
        self.packet_size   = packet_size
        self.severity      = None

        ThreatEvent.event_count += 1
        self.event_id = ThreatEvent.event_count

    def __str__(self):
        return (f"Event #{self.event_id} | {self.ip} | "
                f"port:{self.port} | duration:{self.duration}s | "
                f"failed_logins:{self.failed_logins}")

    def __repr__(self):
        return (f"ThreatEvent(ip='{self.ip}', port={self.port}, "
                f"duration={self.duration}, "
                f"failed_logins={self.failed_logins})")

    def __eq__(self, other):
        return self.ip == other.ip and self.port == other.port

    def to_features(self):
        """Returns 4 features matching training data."""
        return [self.duration, self.packet_size,
                self.port, self.failed_logins]

    def is_suspicious(self):
        suspicious_ports = {22, 3389, 4444, 1337}
        return (self.failed_logins > 3 or
                self.port in suspicious_ports or
                self.duration > 30)


# ── SECTION 2: ThreatModel ABC ───────────────

class ThreatModel(ABC):
    """Abstract base class for all threat detection models."""

    model_registry = {}

    def __init__(self, model_name, version="1.0"):
        self.model_name = model_name
        self.version    = version
        self.is_trained = False
        self.metrics    = {}
        ThreatModel.model_registry[model_name] = self

    @abstractmethod
    def train(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    @abstractmethod
    def predict_proba(self, X):
        pass

    def evaluate(self, X_test, y_test):
        if not self.is_trained:
            raise RuntimeError(f"{self.model_name} not trained yet")

        y_pred = self.predict(X_test)
        self.metrics = {
            "accuracy" : round(accuracy_score(y_test, y_pred),  4),
            "f1"       : round(f1_score(y_test, y_pred),        4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall"   : round(recall_score(y_test, y_pred),    4),
        }
        return self.metrics

    def __str__(self):
        status = "trained" if self.is_trained else "untrained"
        return f"{self.model_name} v{self.version} [{status}]"


# ── SECTION 3: Concrete Models ───────────────

class RFThreatModel(ThreatModel):
    """Random Forest threat detection model."""

    def __init__(self, n_estimators=100, version="1.0"):
        super().__init__("RandomForest", version)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42
        )

    def train(self, X, y):
        self.model.fit(X, y)
        self.is_trained = True
        print(f"✅ {self.model_name} trained on {len(X)} samples")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importance(self, feature_names):
        importances = self.model.feature_importances_
        return sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )


class LogRegThreatModel(ThreatModel):
    """Logistic Regression threat detection model."""

    def __init__(self, version="1.0"):
        super().__init__("LogisticRegression", version)
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(
                random_state=42, max_iter=1000))
        ])

    def train(self, X, y):
        self.model.fit(X, y)
        self.is_trained = True
        print(f"✅ {self.model_name} trained on {len(X)} samples")

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ── SECTION 4: ModelRegistry ─────────────────

class ModelRegistry:
    """Manages all trained threat detection models."""

    def __init__(self):
        self._models = {}

    def register(self, model):
        if not isinstance(model, ThreatModel):
            raise TypeError("Only ThreatModel instances allowed")
        if not model.is_trained:
            raise ValueError(f"{model.model_name} must be trained first")
        self._models[model.model_name] = model
        print(f"✅ Registered: {model}")

    def get(self, model_name):
        return self._models.get(model_name)

    @property
    def best_model(self):
        if not self._models:
            return None
        return max(
            self._models.values(),
            key=lambda m: m.metrics.get("f1", 0)
        )

    @property
    def model_count(self):
        return len(self._models)

    def __len__(self):
        return len(self._models)

    def __str__(self):
        lines = [f"ModelRegistry ({self.model_count} models):"]
        for name, model in self._models.items():
            f1 = model.metrics.get('f1', 'N/A')
            lines.append(f"  {name:<25} F1: {f1}")
        return "\n".join(lines)

    def compare_all(self):
        print("\n=== Model Comparison ===")
        print(f"{'Model':<25} {'Accuracy':<12} "
              f"{'F1':<10} {'Precision':<12} {'Recall'}")
        print("-" * 65)
        for name, model in self._models.items():
            m = model.metrics
            print(f"{name:<25} {m['accuracy']:<12} "
                  f"{m['f1']:<10} {m['precision']:<12} "
                  f"{m['recall']}")


# ── SECTION 5: ThreatDetectionSystem ─────────

class ThreatDetectionSystem:
    """Production-grade threat detection system."""

    def __init__(self, name="SOC-ThreatDetector", version="1.0"):
        self.name        = name
        self.version     = version
        self.registry    = ModelRegistry()
        self.events      = []
        self.predictions = []
        self.created_at  = datetime.now().isoformat()

    def add_model(self, model):
        self.registry.register(model)

    def process_event(self, event):
        if self.registry.model_count == 0:
            raise RuntimeError("No models registered")

        model    = self.registry.best_model
        features = np.array([event.to_features()])

        pred       = model.predict(features)[0]
        proba      = model.predict_proba(features)[0]
        confidence = max(proba)

        result = {
            "event_id"  : event.event_id,
            "ip"        : event.ip,
            "prediction": "MALICIOUS" if pred == 1 else "BENIGN",
            "confidence": round(float(confidence), 4),
            "model_used": model.model_name,
            "flagged"   : bool(pred == 1)
        }

        self.events.append(event)
        self.predictions.append(result)
        return result

    def process_batch(self, events):
        print(f"Processing {len(events)} events...\n")
        results = []
        for event in events:
            result = self.process_event(event)
            flag   = "🚨" if result["flagged"] else "✅"
            print(f"{flag} {result['ip']:<15} | "
                  f"{result['prediction']:<10} | "
                  f"confidence: {result['confidence']:.2%} | "
                  f"model: {result['model_used']}")
            results.append(result)
        return results

    def generate_report(self):
        total     = len(self.predictions)
        malicious = sum(1 for p in self.predictions if p["flagged"])

        report = {
            "system"          : self.name,
            "version"         : self.version,
            "generated_at"    : datetime.now().isoformat(),
            "total_events"    : total,
            "malicious_count" : malicious,
            "benign_count"    : total - malicious,
            "threat_rate"     : round(malicious/total, 4) if total else 0,
            "models_available": list(self.registry._models.keys()),
            "best_model"      : str(self.registry.best_model),
            "predictions"     : self.predictions
        }

        filename = (f"threat_report_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(filename, "w") as f:
            json.dump(report, f, indent=4)

        print(f"\n=== Threat Detection Report ===")
        print(f"Total events  : {total}")
        print(f"Malicious     : {malicious}")
        print(f"Benign        : {total - malicious}")
        print(f"Threat rate   : {report['threat_rate']:.1%}")
        print(f"Report saved  : {filename}")
        return report

    def __str__(self):
        return (f"{self.name} v{self.version} | "
                f"Models: {self.registry.model_count} | "
                f"Events processed: {len(self.events)}")


# ══════════════════════════════════════════════
# MAIN — Run everything
# ══════════════════════════════════════════════

# ── Generate training data ────────────────────
np.random.seed(42)
n = 500

benign = np.column_stack([
    np.random.normal(1.5,  0.5, n//2),
    np.random.normal(512,  50,  n//2),
    np.random.choice([80, 443], n//2),
    np.random.randint(0, 2, n//2),
])

malicious = np.column_stack([
    np.random.normal(45,   10,  n//2),
    np.random.normal(1200, 100, n//2),
    np.random.choice([22, 3389], n//2),
    np.random.randint(5, 15, n//2),
])

X = np.vstack([benign, malicious])
y = np.array([0]*(n//2) + [1]*(n//2))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train models ──────────────────────────────
print("=== Training Models ===\n")
rf_model     = RFThreatModel(n_estimators=100)
logreg_model = LogRegThreatModel()

rf_model.train(X_train, y_train)
logreg_model.train(X_train, y_train)

# ── Evaluate models ───────────────────────────
print("\n=== Evaluating Models ===\n")
feature_names = ["duration", "packet_size", "port", "failed_logins"]

for name, model in ThreatModel.model_registry.items():
    metrics = model.evaluate(X_test, y_test)
    print(f"{model}")
    print(f"  F1: {metrics['f1']} | "
          f"Accuracy: {metrics['accuracy']} | "
          f"Precision: {metrics['precision']} | "
          f"Recall: {metrics['recall']}")
    if hasattr(model, 'feature_importance'):
        top = model.feature_importance(feature_names)[0]
        print(f"  Top feature: {top[0]} ({top[1]:.3f})")
    print()

# ── Build SOC system ──────────────────────────
print("=== Initializing DurkDiggler-SOC ===\n")
soc = ThreatDetectionSystem("DurkDiggler-SOC", version="1.0")
soc.add_model(rf_model)
soc.add_model(logreg_model)

print(f"\n{soc}\n")

# ── Process test events ───────────────────────
test_events = [
    ThreatEvent("192.168.1.10", 443,  1.2,  0,  498),
    ThreatEvent("10.0.0.55",    22,   52.1, 9,  1350),
    ThreatEvent("172.16.0.5",   80,   1.4,  0,  512),
    ThreatEvent("192.168.1.99", 3389, 87.3, 14, 1400),
    ThreatEvent("10.10.10.1",   443,  1.1,  0,  505),
    ThreatEvent("172.16.0.88",  4444, 45.0, 7,  1200),
]

results = soc.process_batch(test_events)
report  = soc.generate_report()