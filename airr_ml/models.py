import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, input_dim=770, latent_dim=64):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, latent_dim=64, output_dim=770):
        super(Decoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class Autoencoder(nn.Module):
    def __init__(self, input_dim=770, latent_dim=64):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(input_dim, latent_dim)
        self.decoder = Decoder(latent_dim, input_dim)

    def forward(self, x):
        latent_vec = self.encoder(x)
        reconstructed_vec = self.decoder(latent_vec)
        return reconstructed_vec

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=770, hidden_dim=256, latent_dim=64, num_classes=1, encoder_path=None):
        super(AttentionMIL, self).__init__()

        # 1. Load the Pre-trained Encoder
        self.feature_extractor = Encoder(input_dim, latent_dim)
        if encoder_path:
             self.feature_extractor.load_state_dict(torch.load(encoder_path))

        # --- FREEZE the encoder ---
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # 2. Attention Network
        self.attention_net = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # 3. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [N_Sequences, 770]

        # 1. Process features with the FROZEN encoder
        H = self.feature_extractor(x)  # Shape: [N_Sequences, 64]

        # 2. Calculate attention
        A_raw = self.attention_net(H)
        A_weights = F.softmax(A_raw, dim=0)

        # 3. Calculate repertoire vector
        M = torch.sum(A_weights * H, dim=0) # Shape: [64]

        # 4. Classify
        M = M.unsqueeze(0) # Shape: [1, 64]
        Y_prob = self.classifier(M)

        return Y_prob, A_weights
