"""Track meaningful validation improvements independently of checkpoint selection."""


class EarlyStopping:
    def __init__(self, config):
        self.patience = config.get("early_stop_patience", 0)
        self.minimum = config.get("early_stop_min_epochs", 0)
        self.relative_delta = config.get("early_stop_relative_delta", 0.0)
        self.reference = float("inf")
        self.last_improvement = 0

    def reached(self, epoch, validation_loss):
        if not self.patience:
            return False
        if validation_loss < self.reference * (1 - self.relative_delta):
            self.reference = validation_loss
            self.last_improvement = epoch
        return epoch >= self.minimum and epoch - self.last_improvement >= self.patience
