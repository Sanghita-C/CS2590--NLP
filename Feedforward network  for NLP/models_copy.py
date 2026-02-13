# models.py

import torch
import torch.nn as nn
from torch import optim
import numpy as np
import random
from typing import List
from sentiment_data import *
from utils import *
from collections import Counter
try:
    import nltk
    from nltk.corpus import stopwords
    # Download stopwords if not already downloaded
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


class SentimentClassifier(object):
    """
    Sentiment classifier base type
    """

    def predict(self, ex_words: List[str]) -> int:
        """
        Makes a prediction on the given sentence
        :param ex_words: words to predict on
        :return: 0 or 1 with the label
        """
        raise Exception("Don't call me, call my subclasses")

    def predict_all(self, all_ex_words: List[List[str]]) -> List[int]:
        """
        You can leave this method with its default implementation, or you can override it to a batched version of
        prediction if you'd like. Since testing only happens once, this is less critical to optimize than training
        for the purposes of this assignment.
        :param all_ex_words: A list of all exs to do prediction on
        :return:
        """
        return [self.predict(ex_words) for ex_words in all_ex_words]


class TrivialSentimentClassifier(SentimentClassifier):
    def predict(self, ex_words: List[str]) -> int:
        """
        :param ex:
        :return: 1, always predicts positive class
        """
        return 1


class FeatureExtractor(object):
    """
    Feature extraction base type. Takes a sentence and returns an indexed list of features.
    """

    def get_indexer(self):
        raise Exception("Don't call me, call my subclasses")

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        """
        Extract features from a sentence represented as a list of words. Includes a flag add_to_indexer to
        :param sentence: words in the example to featurize
        :param add_to_indexer: True if we should grow the dimensionality of the featurizer if new features are encountered.
        At test time, any unseen features should be discarded, but at train time, we probably want to keep growing it.
        :return: A feature vector. We suggest using a Counter[int], which can encode a sparse feature vector (only
        a few indices have nonzero value) in essentially the same way as a map. However, you can use whatever data
        structure you prefer, since this does not interact with the framework code.
        """
        raise Exception("Don't call me, call my subclasses")


class UnigramFeatureExtractor(FeatureExtractor):
    """
    Extracts unigram bag-of-words features from a sentence. It's up to you to decide how you want to handle counts
    and any additional preprocessing you want to do.
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        # Load NLTK stopwords if available, otherwise use empty set
        if NLTK_AVAILABLE:
            self.stopwords = set(stopwords.words('english'))
        else:
            # Fallback to basic stopwords if NLTK not available
            self.stopwords = {'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
                            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
                            'to', 'was', 'were', 'will', 'with', 'this', 'but', 'they',
                            'have', 'had', 'what', 'said', 'each', 'which', 'their', 'time',
                            'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some',
                            'her', 'would', 'make', 'like', 'into', 'him', 'two', 'more',
                            'very', 'after', 'words', 'long', 'than', 'first', 'been', 'call',
                            'who', 'oil', 'sit', 'now', 'find', 'down', 'day', 'did', 'get',
                            'come', 'made', 'may', 'part'}

    def get_indexer(self):
        return self.indexer
    
    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        features = Counter()
        if add_to_indexer:
            for word in sentence:
                word_lower = word.lower()
                # Skip stopwords
                if word_lower not in self.stopwords:
                    self.indexer.add_and_get_index(word_lower)
        for word in sentence:
            word_lower = word.lower()
            # Skip stopwords
            if word_lower in self.stopwords:
                continue
            if not self.indexer.contains(word_lower):
                continue
            features[self.indexer.index_of(word_lower)] += 1
        return features
            


class BigramFeatureExtractor(FeatureExtractor):
    """
    Bigram feature extractor - extracts features for adjacent pairs of words.
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        # Load NLTK stopwords if available, otherwise use fallback
        if NLTK_AVAILABLE:
            self.stopwords = set(stopwords.words('english'))
        else:
            # Fallback to basic stopwords if NLTK not available
            self.stopwords = {'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
                            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
                            'to', 'was', 'were', 'will', 'with', 'this', 'but', 'they',
                            'have', 'had', 'what', 'said', 'each', 'which', 'their', 'time',
                            'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some',
                            'her', 'would', 'make', 'like', 'into', 'him', 'two', 'more',
                            'very', 'after', 'words', 'long', 'than', 'first', 'been', 'call',
                            'who', 'oil', 'sit', 'now', 'find', 'down', 'day', 'did', 'get',
                            'come', 'made', 'may', 'part'}

    def get_indexer(self):
        return self.indexer
    
    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        features = Counter()
        
        if len(sentence) < 2:
            # If sentence has less than 2 words, no bigrams possible
            return features
        
        # Extract bigrams (adjacent word pairs)
        for i in range(len(sentence) - 1):
            word1 = sentence[i].lower()
            word2 = sentence[i + 1].lower()
            
            # Skip stopwords in bigrams
            if word1 in self.stopwords or word2 in self.stopwords:
                continue
            
            # Create bigram feature: "word1_word2"
            bigram = word1 + "_" + word2
            
            if add_to_indexer:
                self.indexer.add_and_get_index(bigram)
            
            if self.indexer.contains(bigram):
                features[self.indexer.index_of(bigram)] += 1
        
        return features


class BetterFeatureExtractor(FeatureExtractor):
    """
    Better feature extractor with multiple enhancements:
    - Unigrams (with stopword removal)
    - Bigrams
    - Word frequency clipping (cap word counts at 3 per sentence)
    - Rare word filtering (discard words that appear less than 2 times in training)
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        # Load NLTK stopwords if available, otherwise use fallback
        if NLTK_AVAILABLE:
            self.stopwords = set(stopwords.words('english'))
        else:
            # Fallback to basic stopwords if NLTK not available
            self.stopwords = {'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
                            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
                            'to', 'was', 'were', 'will', 'with', 'this', 'but', 'they',
                            'have', 'had', 'what', 'said', 'each', 'which', 'their', 'time',
                            'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some',
                            'her', 'would', 'make', 'like', 'into', 'him', 'two', 'more',
                            'very', 'after', 'words', 'long', 'than', 'first', 'been', 'call',
                            'who', 'oil', 'sit', 'now', 'find', 'down', 'day', 'did', 'get',
                            'come', 'made', 'may', 'part'}
        # Track word frequencies across all training examples
        self.word_freqs = Counter()
        self.min_word_freq = 2  # Minimum frequency threshold for rare word filtering
        self.max_word_count = 3  # Maximum count per word per sentence (clipping)

    def get_indexer(self):
        return self.indexer
    
    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        features = Counter()
        
        # Track word frequencies during training (first pass)
        if add_to_indexer:
            for word in sentence:
                word_lower = word.lower()
                if word_lower not in self.stopwords:
                    self.word_freqs[word_lower] += 1
        
        # Extract unigrams with enhancements
        word_counts_in_sentence = Counter()  # Track counts within this sentence for clipping
        for word in sentence:
            word_lower = word.lower()
            
            # Skip stopwords
            if word_lower in self.stopwords:
                continue
            
            # Skip rare words (only during testing, after frequencies are built)
            if not add_to_indexer:
                if self.word_freqs[word_lower] < self.min_word_freq:
                    continue
            
            word_counts_in_sentence[word_lower] += 1
        
        # Add unigram features with clipping
        for word_lower, count in word_counts_in_sentence.items():
            if add_to_indexer:
                self.indexer.add_and_get_index(word_lower)
            
            if self.indexer.contains(word_lower):
                # Clip word count per sentence (max 3 occurrences)
                clipped_count = min(count, self.max_word_count)
                features[self.indexer.index_of(word_lower)] += clipped_count
        
        # Extract bigrams
        if len(sentence) >= 2:
            for i in range(len(sentence) - 1):
                word1 = sentence[i].lower()
                word2 = sentence[i + 1].lower()
                
                # Skip if either word is a stopword
                if word1 in self.stopwords or word2 in self.stopwords:
                    continue
                
                # Skip if either word is rare (during testing)
                if not add_to_indexer:
                    if self.word_freqs[word1] < self.min_word_freq or self.word_freqs[word2] < self.min_word_freq:
                        continue
                
                # Create bigram feature
                bigram = word1 + "_" + word2
                
                if add_to_indexer:
                    self.indexer.add_and_get_index(bigram)
                
                if self.indexer.contains(bigram):
                    features[self.indexer.index_of(bigram)] += 1
        
        return features


class LogisticRegressionClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self, learning_rate, num_iterations, feat_extractor: FeatureExtractor, 
                 lr_schedule=None, lr_decay_factor=0.9, lr_decay_epochs=10):
        self.initial_learning_rate = learning_rate
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        # Only use schedule if explicitly provided (not None)
        self.use_schedule = lr_schedule is not None
        self.lr_schedule = lr_schedule if self.use_schedule else 'constant'  # 'constant', 'decay', 'inverse_t'
        self.lr_decay_factor = lr_decay_factor  # For 'decay' schedule
        self.lr_decay_epochs = lr_decay_epochs  # For 'decay' schedule
        self.weight_vector = None
        self.bias = 0.0
        self.feat_extractor = feat_extractor
        self.indexer = feat_extractor.get_indexer()
        self.vocab_size = len(self.indexer)
    
    def _get_learning_rate(self, epoch):
        """Compute learning rate based on schedule."""
        if self.lr_schedule == 'constant':
            return self.initial_learning_rate
        elif self.lr_schedule == 'decay':
            # Decrease by factor every lr_decay_epochs
            decay_steps = epoch // self.lr_decay_epochs
            return self.initial_learning_rate * (self.lr_decay_factor ** decay_steps)
        elif self.lr_schedule == 'inverse_t':
            # Decrease like 1/t where t is iteration number (epoch + 1)
            return self.initial_learning_rate / (epoch + 1)
        else:
            return self.initial_learning_rate
    
    def _compute_log_likelihood(self, X, y):
        """Compute total log likelihood (negative of loss) for the entire dataset."""
        total_log_likelihood = 0.0
        y = np.asarray(y).flatten()
        
        for i in range(len(X)):
            data_point = X[i]
            y_label = y[i]
            
            # Compute prediction
            z = 0.0
            for word_index, count in data_point.items():
                if word_index < len(self.weight_vector):
                    z += self.weight_vector[word_index] * count
            z += self.bias
            
            y_hat = 1 / (1 + np.exp(-z))
            y_hat_clipped = np.clip(y_hat, 1e-15, 1 - 1e-15)
            
            # Log likelihood (negative of loss)
            log_likelihood = y_label * np.log(y_hat_clipped) + (1 - y_label) * np.log(1 - y_hat_clipped)
            total_log_likelihood += log_likelihood
        
        return total_log_likelihood
    
    def fit(self, X, y, dev_X=None, dev_y=None, track_metrics=False):
        """
        Fit the model with optional metric tracking.
        :param X: training features
        :param y: training labels
        :param dev_X: development features (optional, for tracking dev accuracy)
        :param dev_y: development labels (optional, for tracking dev accuracy)
        :param track_metrics: if True, return tracking data
        :return: self or (self, metrics_dict)
        """
        self.weight_vector = np.zeros(self.vocab_size)
        self.bias = 0.0

        y = np.asarray(y).flatten()
        
        # Tracking lists
        train_log_likelihoods = []
        dev_accuracies = []
        iterations = []

        for epoch in range(self.num_iterations):
            # Update learning rate based on schedule (only if schedule is enabled)
            if self.use_schedule:
                self.learning_rate = self._get_learning_rate(epoch)
            
            # Shuffle data for each epoch (best practice for SGD)
            indices = list(range(len(X)))
            random.shuffle(indices)
            
            total_loss = 0.0
            num_examples = 0
            
            for idx in indices:
                data_point = X[idx]
                y_label = y[idx]
                
                # Compute prediction for this example
                z = 0.0
                for word_index, count in data_point.items():
                    if word_index < len(self.weight_vector):
                        z += self.weight_vector[word_index] * count
                z += self.bias

                y_hat = 1 / (1 + np.exp(-z))
                
                # Clip y_hat for numerical stability (avoid log(0) or log(1))
                y_hat_clipped = np.clip(y_hat, 1e-15, 1 - 1e-15)
                
                # Compute loss for this example
                loss = -y_label * np.log(y_hat_clipped) - (1 - y_label) * np.log(1 - y_hat_clipped)
                total_loss += loss
                num_examples += 1
                
                # Compute gradients for this single example (SGD)
                dw = np.zeros(self.vocab_size)
                db = (y_hat - y_label)  # Bias gradient
                
                for word_index, count in data_point.items():
                    if word_index < len(self.weight_vector):
                        dw[word_index] = count * (y_hat - y_label)  # Weight gradient
                
                # Update weights immediately after each example (SGD)
                self.weight_vector -= self.learning_rate * dw
                self.bias -= self.learning_rate * db
            
            # Print average loss for this epoch
            avg_loss = total_loss / num_examples if num_examples > 0 else 0.0
            if self.use_schedule:
                print(f"Epoch {epoch + 1}/{self.num_iterations}, LR: {self.learning_rate:.6f}, Average Loss: {avg_loss:.6f}")
            else:
                print(f"Epoch {epoch + 1}/{self.num_iterations}, Average Loss: {avg_loss:.6f}")
            
            # Track metrics if requested
            if track_metrics:
                # Compute training log likelihood
                train_log_likelihood = self._compute_log_likelihood(X, y)
                train_log_likelihoods.append(train_log_likelihood)
                
                # Compute dev accuracy if dev set provided
                if dev_X is not None and dev_y is not None:
                    dev_predictions = []
                    for i in range(len(dev_X)):
                        dev_predictions.append(self._predict_single(dev_X[i]))
                    dev_acc = np.mean(np.array(dev_predictions) == np.array(dev_y))
                    dev_accuracies.append(dev_acc)
                else:
                    dev_accuracies.append(None)
                
                iterations.append(epoch + 1)
        
        if track_metrics:
            metrics = {
                'iterations': iterations,
                'train_log_likelihoods': train_log_likelihoods,
                'dev_accuracies': dev_accuracies
            }
            return self, metrics
        
        return self
    
    def _predict_single(self, data_point):
        """Predict label for a single data point."""
        z = 0.0
        for word_index, count in data_point.items():
            if word_index < len(self.weight_vector):
                z += self.weight_vector[word_index] * count
        z += self.bias
        y_hat = 1 / (1 + np.exp(-z))
        return 1 if y_hat > 0.5 else 0
    

    def compute_loss_gradient(self, X,y,y_hat_vec,weight_vector,bias):
        # Clip y_hat_vec COPY for loss calculation to avoid numerical issues with log(0) or log(1)
        # But use original y_hat_vec for gradients (gradients should use unclipped values)
        y_hat_vec_clipped = np.clip(y_hat_vec, 1e-15, 1 - 1e-15)
        loss = -np.sum(y*np.log(y_hat_vec_clipped) + (1-y)*np.log(1-y_hat_vec_clipped))
        dw = np.zeros(self.vocab_size)
        db = 0.0
        for i in range(len(X)):
            data_point = X[i]
            # Bias gradient should be accumulated ONCE per example (not once per feature)
            # Use original (unclipped) y_hat_vec for gradients
            db += (y_hat_vec[i] - y[i])
            for word_index, count in data_point.items():
                if word_index < len(self.weight_vector):
                    dw[word_index] += count * (y_hat_vec[i] - y[i])
        
        # Average gradients over examples
        n_examples = len(X)
        dw /= n_examples
        db /= n_examples
        
        return loss,dw,db

    def predict(self, ex_words: List[str]) -> int:

        features = self.feat_extractor.extract_features(ex_words, add_to_indexer=False)
        z = 0.0
        for word_index, count in features.items():
            if word_index < len(self.weight_vector):
                z += self.weight_vector[word_index] * count
        z+= self.bias
        Y_hat = 1/(1 + np.exp(-z))
        # Use strict threshold so Y_hat==0.5 doesn't default to positive for all-zero weights
        return 1 if Y_hat > 0.5 else 0


            


    


def train_logistic_regression(train_exs: List[SentimentExample], feat_extractor: FeatureExtractor,
                              dev_exs: List[SentimentExample] = None,
                              learning_rate=0.05, num_iterations=20,
                              lr_schedule=None, lr_decay_factor=0.9, lr_decay_epochs=10,
                              track_metrics=False) -> LogisticRegressionClassifier:
    """
    Train a logistic regression model.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :param dev_exs: development set (optional, for tracking dev accuracy)
    :param learning_rate: initial learning rate
    :param num_iterations: number of training iterations/epochs
    :param lr_schedule: 'constant', 'decay', or 'inverse_t'
    :param lr_decay_factor: decay factor for 'decay' schedule
    :param lr_decay_epochs: epochs between decay for 'decay' schedule
    :param track_metrics: if True, return metrics for plotting
    :return: trained LogisticRegressionClassifier model (or tuple with metrics if track_metrics=True)
    """
    
    X = []
    y = []
    for example in train_exs:
        features = feat_extractor.extract_features(example.words, add_to_indexer=True)
        X.append(features)
        y.append(example.label)
    
    dev_X = None
    dev_y = None
    if dev_exs is not None:
        dev_X = []
        dev_y = []
        for example in dev_exs:
            features = feat_extractor.extract_features(example.words, add_to_indexer=False)
            dev_X.append(features)
            dev_y.append(example.label)
    
    # Only pass schedule parameters if schedule is provided
    if lr_schedule is not None:
        model = LogisticRegressionClassifier(
            learning_rate=learning_rate,
            num_iterations=num_iterations,
            feat_extractor=feat_extractor,
            lr_schedule=lr_schedule,
            lr_decay_factor=lr_decay_factor,
            lr_decay_epochs=lr_decay_epochs
        )
    else:
        # Normal flow - no schedule
        model = LogisticRegressionClassifier(
            learning_rate=learning_rate,
            num_iterations=num_iterations,
            feat_extractor=feat_extractor
        )
    
    result = model.fit(X, y, dev_X=dev_X, dev_y=dev_y, track_metrics=track_metrics)
    
    if track_metrics:
        return result  # Returns (model, metrics)
    return model 




 


    


def train_linear_model(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample]) -> SentimentClassifier:
    """
    Main entry point for your linear model. You may modify this, but do not need to.
    :param args: args bundle from sentiment_classifier.py
    :param train_exs: training set, List of SentimentExample objects
    :param dev_exs: dev set, List of SentimentExample objects. You can use this for validation throughout the training
    process, but you should *not* directly train on this data.
    :return: trained SentimentClassifier model, of whichever type is specified
    """
    # Initialize feature extractor
    if args.model == "TRIVIAL":
        feat_extractor = None
    elif args.feats == "UNIGRAM":
        # Add additional preprocessing code here
        feat_extractor = UnigramFeatureExtractor(Indexer())
    elif args.feats == "BIGRAM":
        # Add additional preprocessing code here
        feat_extractor = BigramFeatureExtractor(Indexer())
    elif args.feats == "BETTER":
        # Add additional preprocessing code here
        feat_extractor = BetterFeatureExtractor(Indexer())
    else:
        raise Exception("Pass in UNIGRAM, BIGRAM, or BETTER to run the appropriate system")

    # Train the model
    # Only use schedule if explicitly provided via args
    lr_schedule = getattr(args, 'lr_schedule', None)
    lr_decay_factor = getattr(args, 'lr_decay_factor', 0.9)
    lr_decay_epochs = getattr(args, 'lr_decay_epochs', 10)
    
    # Only pass schedule parameters if schedule is explicitly set
    if lr_schedule is not None:
        model = train_logistic_regression(
            train_exs, 
            feat_extractor,
            dev_exs=dev_exs if hasattr(args, 'test') and args.test else None,
            learning_rate=args.lr,
            num_iterations=args.num_epochs,
            lr_schedule=lr_schedule,
            lr_decay_factor=lr_decay_factor,
            lr_decay_epochs=lr_decay_epochs,
            track_metrics=getattr(args, 'track_metrics', False)
        )
    else:
        # Normal flow - no schedule, no metric tracking
        model = train_logistic_regression(
            train_exs, 
            feat_extractor,
            dev_exs=None,
            learning_rate=args.lr,
            num_iterations=args.num_epochs,
            lr_schedule=None,
            track_metrics=False
        )
    return model

class FeedForwardNetwork(nn.Module):
    """
    Input will be tensor of list of sentences.
    Then get the embedding layer from the word_embeddings.
    average it and then pass it to the feedforward network
    The feedforward will be ( to start with):
     - 2 hidden layers 
     - use relu after each layer
     - use log softmax at the end 

     the forward function should return the log probabilities of each class
    """
    def __init__(self, word_embeddings: WordEmbeddings, use_cnn=False):
        super(FeedForwardNetwork, self).__init__()
        self.word_embeddings = word_embeddings
        self.use_cnn = use_cnn
        # Set padding_idx=0 for PAD token (index 0 in word_embeddings)
        self.input_layer = word_embeddings.get_initialized_embedding_layer(frozen=True)
        # Note: If embedding layer doesn't support padding_idx, we'll handle padding manually
        embedding_dim = word_embeddings.get_embedding_length()
        
        if use_cnn:
            # CNN Architecture
            # 1D Convolutions for text (applied over sequence length)
            self.conv1 = nn.Conv1d(in_channels=embedding_dim, out_channels=100, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(in_channels=100, out_channels=100, kernel_size=3, padding=1)
            # Global max pooling will be applied in forward
            self.dropout1 = nn.Dropout(0.3)
            self.hidden_layer = nn.Linear(100, 100)
            self.dropout2 = nn.Dropout(0.3)
            self.output_layer = nn.Linear(100, 2)
        else:
            # Original DAN Architecture (averaging)
            self.hidden_layer1 = nn.Linear(embedding_dim, 20)
            self.dropout1 = nn.Dropout(0.1)
            self.hidden_layer2 = nn.Linear(20, 20)
            self.dropout2 = nn.Dropout(0.1)
            self.hidden_layer3 = nn.Linear(20, 20)
            self.dropout3 = nn.Dropout(0.1)
            self.output_layer = nn.Linear(20, 2)
    

    def forward(self, train_sentence_indices, lengths=None):
        """
        Forward pass that handles both single examples and batches.
        :param train_sentence_indices: Can be a list (single example) or 2D tensor (batch)
        :param lengths: List of actual lengths (excluding padding) for each sequence in batch. None for single example.
        :return: log_softmax output
        """
        # Check if input is a batch (2D) or single example (1D list)
        is_batch = isinstance(train_sentence_indices, torch.Tensor) and train_sentence_indices.dim() == 2
        
        if not is_batch:
            # Single example: convert to tensor and add batch dimension
            if isinstance(train_sentence_indices, list):
                train_sentence_indices = torch.tensor(train_sentence_indices, dtype=torch.long)
            # Add batch dimension: [seq_len] -> [1, seq_len]
            train_sentence_indices = train_sentence_indices.unsqueeze(0)
            batch_size = 1
        else:
            # Batch: already a 2D tensor [batch_size, max_seq_len]
            batch_size = train_sentence_indices.size(0)
        
        embedded_sentences = self.input_layer(train_sentence_indices)  # [batch_size, seq_len, embedding_dim]
        
        if self.use_cnn:
            # CNN path
            # Reshape for Conv1d: (batch, channels, sequence_length)
            embedded = embedded_sentences.transpose(1, 2)  # [batch_size, embedding_dim, seq_len]
            
            # Apply convolutions
            conv1_out = torch.relu(self.conv1(embedded))  # [batch_size, 100, seq_len]
            conv2_out = torch.relu(self.conv2(conv1_out))  # [batch_size, 100, seq_len]
            
            # Global max pooling over sequence length
            pooled = torch.max(conv2_out, dim=2)[0]  # [batch_size, 100]
            
            # Fully connected layers with dropout
            pooled = self.dropout1(pooled)  # Apply dropout after pooling
            hidden = torch.relu(self.hidden_layer(pooled))  # [batch_size, 100]
            hidden = self.dropout2(hidden)  # Apply dropout after hidden layer
            output = self.output_layer(hidden)  # [batch_size, 2]
        else:
            # Original DAN path (averaging)
            # Average over sequence length, handling padding if needed
            if lengths is not None:
                # Mask out padding positions before averaging
                mask = torch.zeros_like(embedded_sentences[:, :, 0])  # [batch_size, seq_len]
                for i, length in enumerate(lengths):
                    mask[i, :length] = 1.0
                mask = mask.unsqueeze(-1)  # [batch_size, seq_len, 1]
                masked_embedded = embedded_sentences * mask
                average_embedded_sentences = masked_embedded.sum(dim=1) / mask.sum(dim=1)  # [batch_size, embedding_dim]
            else:
                # No padding mask needed (single example or all same length)
                average_embedded_sentences = torch.mean(embedded_sentences, dim=1)  # [batch_size, embedding_dim]
            
            hidden_layer1_output = torch.relu(self.hidden_layer1(average_embedded_sentences))  # [batch_size, 20]
            hidden_layer1_output = self.dropout1(hidden_layer1_output)  # Apply dropout
            hidden_layer2_output = torch.relu(self.hidden_layer2(hidden_layer1_output))  # [batch_size, 20]
            hidden_layer2_output = self.dropout2(hidden_layer2_output)  # Apply dropout
            hidden_layer3_output = torch.relu(self.hidden_layer3(hidden_layer2_output))  # [batch_size, 20]
            hidden_layer3_output = self.dropout3(hidden_layer3_output)  # Apply dropout
            output = self.output_layer(hidden_layer3_output)  # [batch_size, 2]
        
        log_softmax_output = torch.log_softmax(output, dim=-1)
        
        # If single example, remove batch dimension for backward compatibility
        if batch_size == 1 and not is_batch:
            log_softmax_output = log_softmax_output.squeeze(0)  # [2]
        
        return log_softmax_output



class NeuralSentimentClassifier(SentimentClassifier):
    """
    Implement your NeuralSentimentClassifier here. This should wrap an instance of the network with learned weights
    along with everything needed to run it on new data (word embeddings, etc.)
    """
    def __init__(self, network, word_embeddings):
        super(NeuralSentimentClassifier, self).__init__()
        self.network = network
        self.word_embeddings = word_embeddings
        

    def predict(self, ex_words: List[str])->int:
        # Set model to eval mode to disable dropout during inference
        self.network.eval()
        
        # get the indices for the words in the sentences
        test_sentence_indices = []
        # Logic to get indices for the words in the sentences
        for word in ex_words:
            word = word.lower()
            if self.word_embeddings.word_indexer.contains(word):
                test_sentence_indices.append(self.word_embeddings.word_indexer.index_of(word))
            else:
                test_sentence_indices.append(self.word_embeddings.word_indexer.index_of("UNK"))
        

        test_sentence_indices = torch.tensor(test_sentence_indices, dtype=torch.long)
        
        # Disable gradient computation during inference
        with torch.no_grad():
            probabilities = self.network(test_sentence_indices)
        
        predictions = torch.argmax(probabilities, dim=0)
        #Todo : should we return the probabilities or the predictions?
        return predictions.item()

def evaluate(classifier, exs):
    """
    Evaluates a given classifier on the given examples
    :param classifier: classifier to evaluate
    :param exs: the list of SentimentExamples to evaluate on
    :return: None (but prints output)
    """
    return print_evaluation([ex.label for ex in exs], classifier.predict_all([ex.words for ex in exs]))   

def print_evaluation(golds: List[int], predictions: List[int]):
    """
    Prints evaluation statistics comparing golds and predictions, each of which is a sequence of 0/1 labels.
    Prints accuracy as well as precision/recall/F1 of the positive class, which can sometimes be informative if either
    the golds or predictions are highly biased.

    :param golds: gold labels
    :param predictions: pred labels
    :return:
    """
    num_correct = 0
    num_pos_correct = 0
    num_pred = 0
    num_gold = 0
    num_total = 0
    if len(golds) != len(predictions):
        raise Exception("Mismatched gold/pred lengths: %i / %i" % (len(golds), len(predictions)))
    for idx in range(0, len(golds)):
        gold = golds[idx]
        prediction = predictions[idx]
        if prediction == gold:
            num_correct += 1
        if prediction == 1:
            num_pred += 1
        if gold == 1:
            num_gold += 1
        if prediction == 1 and gold == 1:
            num_pos_correct += 1
        num_total += 1
    acc = float(num_correct) / num_total
    output_str = "Accuracy: %i / %i = %f" % (num_correct, num_total, acc)
    prec = float(num_pos_correct) / num_pred if num_pred > 0 else 0.0
    rec = float(num_pos_correct) / num_gold if num_gold > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec > 0 and rec > 0 else 0.0
    output_str += ";\nPrecision (fraction of predicted positives that are correct): %i / %i = %f" % (num_pos_correct, num_pred, prec)
    output_str += ";\nRecall (fraction of true positives predicted correctly): %i / %i = %f" % (num_pos_correct, num_gold, rec)
    output_str += ";\nF1 (harmonic mean of precision and recall): %f;\n" % f1
    print(output_str)
    return acc, f1, output_str 


def train_deep_averaging_network(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    Main entry point for your deep averaging network model.
    :param args: Command-line args so you can access them here
    :param train_exs: training examples
    :param dev_exs: development set, in case you wish to evaluate your model during training
    :param word_embeddings: set of loaded word embeddings
    :return: A trained NeuralSentimentClassifier model
    """

    """
    The training will do the following things: 
    - get the indexes for the word in the sentences 
    - Instantiate the feedforward network
    - pass the indices of the sentences to the feedforward network
    - use the feedforward to get the log probabilities of each class
    - then you get the loss and backpropagate it
    - then you update the weights of the feedforward network
    - you repeat this for a number of epochs
    - keep a variable in function called test and set to false by default
    - only mark it true during local testing
    - if true you use the dev set to eval
    -  for that you need to instantiate neural sentiment classifier and pass it the feedforward network and the word embeddings.
    - you then use the neural sentiment classifier to get the classification 
    - you can create eval functions to get the accuracy, f1 score, and other metrics

    Then you return the neural sentiment classifier with network and word embeddings passed in 
    """
    train_exs_indices = []
    for example in train_exs:
        sentence_indices = []
        for word in example.words:
            if word_embeddings.word_indexer.contains(word):
                sentence_indices.append(word_embeddings.word_indexer.index_of(word))
            else:
                sentence_indices.append(word_embeddings.word_indexer.index_of("UNK"))
        train_exs_indices.append(sentence_indices)

    # Use CNN architecture if --cnn flag is set
    use_cnn = hasattr(args, 'cnn') and args.cnn
    model = FeedForwardNetwork(word_embeddings, use_cnn=False)
    # Optimizer settings:
    optimizer = optim.Adam(model.parameters(), lr = 0.001)
    # Training loop:
    num_epochs = 400

    loss_function = nn.CrossEntropyLoss()
        #ToDo: check what output should the model give - probability or log probability 

    # Set model to training mode (enables dropout)
    model.train()
    
    # Get batch size from args (default is 1 for single example processing)
    batch_size = args.batch_size if hasattr(args, 'batch_size') else 1

    for epoch in range(num_epochs):
        # Shuffle data for each epoch
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        # Optional: track average loss for monitoring (not needed for training)
        total_loss = 0.0
        num_examples = 0
        
        if batch_size > 1:
            # Batch processing
            for batch_start in range(0, len(indices[:1000]), batch_size):
                batch_end = min(batch_start + batch_size, len(indices[:1000]))
                batch_indices = indices[batch_start:batch_end]
                
                # Prepare batch: pad sequences to same length
                batch_sentences = []
                batch_labels = []
                batch_lengths = []
                
                max_len = 0
                for i in batch_indices:
                    sentence_indices = train_exs_indices[i]
                    batch_lengths.append(len(sentence_indices))
                    max_len = max(max_len, len(sentence_indices))
                    batch_labels.append(train_exs[i].label)
                
                # Pad all sequences to max_len
                for i in batch_indices:
                    sentence_indices = train_exs_indices[i]
                    # Pad with 0 (PAD token index)
                    padded = sentence_indices + [0] * (max_len - len(sentence_indices))
                    batch_sentences.append(padded)
                
                # Convert to tensors
                batch_sentences_tensor = torch.tensor(batch_sentences, dtype=torch.long)  # [batch_size, max_len]
                batch_labels_tensor = torch.tensor(batch_labels, dtype=torch.long)  # [batch_size]
                
                # Forward pass
                log_probs = model.forward(batch_sentences_tensor, lengths=batch_lengths)  # [batch_size, 2]
                loss = loss_function(log_probs, batch_labels_tensor)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Track loss
                total_loss += loss.item() * len(batch_indices)
                num_examples += len(batch_indices)
        else:
            # Single example processing (original flow)
            for i in indices[:1000]:  # Use shuffled indices, but still limit to 1000 for now
                sentence_indices = train_exs_indices[i]
                log_probs = model.forward(sentence_indices)
                loss = loss_function(log_probs, torch.tensor(train_exs[i].label, dtype=torch.long))
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Track loss for monitoring (using .item() to get scalar value)
                total_loss += loss.item()
                num_examples += 1
        
        # Print average loss for the epoch
        avg_loss = total_loss / num_examples if num_examples > 0 else 0.0
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")

    prediction_model = NeuralSentimentClassifier(model, word_embeddings)

    # Only evaluate on dev set if args.test is True (safely check if attribute exists)
    if hasattr(args, 'test') and args.test == True: 
        dev_acc, dev_f1, dev_out = evaluate(prediction_model, dev_exs)
        print(f"Dev Accuracy: {dev_acc}, Dev F1: {dev_f1}")
        print(f"Dev Output: {dev_out}")

    # Set model to eval mode before returning (for consistent evaluation)
    model.eval()
    
    return prediction_model

