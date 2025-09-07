# imported necessary libraries
import numpy as np
import pandas as pd

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing   import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


# MLModel is the class for a sample model 
class MLModel():
    def __init__(self) -> None:
        pass

    def train(self, X):
        NotImplemented
    
    def predict(self, X):
        NotImplemented
    

# TextSeqModel is class for the text sequence dataset using a GRU-based neural network
class TextSeqModel(MLModel):
    def __init__(self) -> None:
        # Define network parameters
        embedding_dim = 8   # Size of embedding vector
        gru_units = 16      # GRU hidden layer size

        # Build a sequential neural network model
        self.model = Sequential([
            Embedding(input_dim=10, output_dim=embedding_dim, input_length=50),   # this is the input embedding layer with 10 input tokens i.e  digits 0,1,..,9.embedding_dim is set to 8 means each token in the input will be represented as an 8-dimensional vector  and input_len is set to 50 as each dataset is of maximum 50 digits
            GRU(gru_units, return_sequences=False),  #defined a GRU model which returns only final output
            Dropout(0.2),      # set different dropout layer 0.2, 0.3, 0.4, 0.5 and got the maximum accuracy for this probability
            Dense(1, activation='sigmoid')  # used sigmoid function for the output then later we adjust it to nearest of 0 or 1
        ])

        optimizer = Adam(learning_rate=0.001)     # It adjusts the learning rate dynamically during training, which makes it very effective for handling sparse data and fast convergence.
        self.model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
        #Since model is predicting binary labels (0 or 1) and outputs probabilities via the sigmoid activation,this is ideal loss function to measure the error between the predicted probability and the true binary outcome. This ensures accurate learning and fast convergence for binary classification problems.
    def preprocess_df(self,df):      
        df['input_list'] = df['input_str'].apply(lambda x: [int(digit) for digit in x])   # before training, preprocessing is done to make list of integers from the string input data
        return df
    
    


    def train(self, train_X, train_y, valid_X, valid_y):
        train_X = self.preprocess_df(train_X)
        train_X = np.array(train_X['input_list'].tolist())

        valid_X = self.preprocess_df(valid_X)
        valid_X = np.array(valid_X['input_list'].tolist())

        self.model.fit(train_X, train_y,
                    epochs=200,         #we tried various epoch and batch size and found this to optimal among them to manage the balance between the overfitting and underfitting
                    batch_size=32,
                    validation_data=(valid_X, valid_y)
        )

    
    def predict(self, X):
        X = self.preprocess_df(X)
        X = np.array(X['input_list'].tolist())

        preds = self.model.predict(X)
        preds =  (preds >= 0.5).astype(int)   #here model predicts for the preprocessed X and set to nearest integer  and returns the prediction value
        return preds

# EmoticonModel is a class for classifying emoticon inputs using a stacking ensemble of multiple machine learning models
class EmoticonModel(MLModel):
    def __init__(self) -> None:
        # Initialized base models for stacking 
        log_reg = LogisticRegression(max_iter=5000,C=100)  # LR model with a high number of iterations for convergence
        svm_model = SVC(C=10,kernel='linear')   # Support Vector Classifier with linear kernel  and C to be 10 gives the best accuracy among several possible values of C and used gamma to be default taken 
        rf_model = RandomForestClassifier(min_samples_split=5, n_estimators=200)   # Random Forest model with 200 trees and a minimum of 5 samples for splitting settings gave the highest accuracy 
        extra_trees_model = ExtraTreesClassifier(min_samples_split= 5, n_estimators=200)   #used this with same hyperparameters, for faster than RF classification 
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64),activation='tanh',learning_rate='adaptive', learning_rate_init=0.001, max_iter=1000)   # used Multi-layer Perceptron with two hidden layers and adaptive learning rate and convergences atmost 1000 iteration to fast and maximum accuracy
        base_models = [
            ('logreg', log_reg),
            ('svm',svm_model),
            ('rf', rf_model),
            ('extra_trees',extra_trees_model),
            ('mlp', mlp)
        ]
        meta_learner = LogisticRegression()   # Final estimator for stacking, using logistic regression for its simplicity and effectiveness
        self.stacking_clf = StackingClassifier(estimators=base_models, final_estimator=meta_learner)
        self.enc = OneHotEncoder(handle_unknown='ignore')   # used One-hot encoder to transform emoticon data into a format suitable for model training 
    
    def preprocess_emoticons(self,emoticons):      # here transformed each emoticon string into a list of characters for each input preprocessing  
        return [[c for c in emoticon] for emoticon in emoticons]     
    
    def train(self,X,y) -> None:  
        X = pd.DataFrame(self.preprocess_emoticons(X))     # Preprocessed emoticons
        self.enc.fit(X)                                    # then fitted the encoder on the processed emoticons
        X = self.enc.transform(X)                          # then transformed those emoticons into one-hot encoded format
        self.stacking_clf.fit(X, y)                        # Fit the stacking classifier on the transformed emoticons and their labels

    def predict(self, X):
        X = pd.DataFrame(self.preprocess_emoticons(X))     # Preprocess X for prediction
        X = self.enc.transform(X)                          # Transformed the emoticons using the fitted encoder
        return self.stacking_clf.predict(X)                # then returned predictions from the stacking classifier
    
class FeatureModel(MLModel):

    def __init__(self) -> None:          
        self.svm_model = SVC(C=0.1,kernel='linear')    # used a linear SVM model with regularization strength C=0.1 for the best possible hyperparameter values for maximum accuracy for svm model
        self.scaler = StandardScaler()                 #  normalized features
        self.pca = PCA(n_components=0.95)              # reduced dimension by keeping the variance of 95% to not loose too much features

    def train(self, X, y) -> None:
        X = np.reshape(X, (7080,13*768))    # for training compatibiliy of SVM we changed the dimension of input from 3D to 2D
        X = self.scaler.fit_transform(X)    # here normalization of the features are done
        self.pca.fit(X)                     # then fitted PCA to X and transform to reduced dimensions
        X = self.pca.transform(X)
        self.svm_model.fit(X, y)            # trained the SVM model on the processed features

    def predict(self, X):
        X = np.reshape(X, (2232,13*768))    # reshape and normalize X
        X = self.scaler.transform(X)
        X = self.pca.transform(X)           # applied PCA transformation to the test(X) data
        return self.svm_model.predict(X)    # returned the prediction 
    
class CombinedModel(MLModel):
    def __init__(self) -> None:
        
        self.log_reg = LogisticRegression(max_iter=5000,C=100,solver='saga')     # used logistic regression with high iterations and regularization (C=100) for precise fitting and saga for handling high dimensionality 
        self.enc = OneHotEncoder(handle_unknown='ignore')
        self.scaler = StandardScaler()
        self.pca1 = PCA(n_components=0.95)     # used two pca for reducing dimensions without loosing of much information for both feature and combined data
        self.pca2 = PCA(n_components=0.95)

    def preprocess_emoticons(self,emoticons):    # for preprocessing emoticons into individual characters for encoding
        return [[c for c in emoticon] for emoticon in emoticons]
    
    def preprocess_df(self,df):    # for preprocessing input string to a list of digits for text sequence data
        df['input_list'] = df['input_str'].apply(lambda x: [int(digit) for digit in x])
        return df

    def train(self, X1, X2, X3, y) -> None:
        # processed emoticon data by converting and encoding it
        X2 = pd.DataFrame(self.preprocess_emoticons(X2))
        self.enc.fit(X2)
        X2 = self.enc.transform(X2)
        X2 = np.array(X2.toarray())  # converted the sparse matrix to array

        # Flatten and normalize feature data, then applied PCA for dimensionality reduction
        X1 = np.reshape(X1, (7080,13*768))
        X1 = self.scaler.fit_transform(X1)
        self.pca1.fit(X1)
        X1 = self.pca1.transform(X1)

        # processed text sequence data by converting it into lists of digits
        X3 = self.preprocess_df(X3)
        X3 = np.array(X3['input_list'].tolist())
        
        # after which combined all processed data (features, emoticons, text) and apply PCA
        X = np.column_stack([X1,X2,X3])
        self.pca2.fit(X)
        X = self.pca2.transform(X)
        
        # then trained the logistic regression model
        self.log_reg.fit(X,y)

    def predict(self, X1, X2, X3):   # here we are to predict for X1,X2,X3
        # Process and encode emoticons
        X2 = pd.DataFrame(self.preprocess_emoticons(X2))
        X2 = self.enc.transform(X2)
        X2 = np.array(X2.toarray())
       

        # Flattened and normalized feature data, apply PCA
        X1 = np.reshape(X1, (2232,13*768))
        X1 = self.scaler.fit_transform(X1)
        X1 = self.pca1.transform(X1)

        
        # Converted text sequences to lists of digits
        X3 = self.preprocess_df(X3)
        X3 = np.array(X3['input_list'].tolist())
        
        # Combine all processed data and apply PCA, then predict with the trained model
        X = np.column_stack([X1,X2,X3])
        X = self.pca2.transform(X)
 
        # returned the combined prediction X
        return self.log_reg.predict(X)
    


def save_predictions_to_file(predictions, filename):   # Function to save predictions into a text file
    with open(filename, 'w') as f:
        for pred in predictions:
            f.write(f"{int(pred)}\n")

if __name__ == '__main__':
    # it is assumed that the dataset folder is in same folder as 18.py
    # read test datasets
    test_feat_X = np.load("datasets/test/test_feature.npz", allow_pickle=True)['features']
    test_emoticon_X = pd.read_csv("datasets/test/test_emoticon.csv")['input_emoticon']
    test_seq_X = pd.DataFrame(pd.read_csv("datasets/test/test_text_seq.csv")['input_str'])
    
    #read the train datasets
    train_emoticon_df = pd.read_csv("datasets/train/train_emoticon.csv")
    train_emoticon_X = train_emoticon_df['input_emoticon']
    train_emoticon_Y = train_emoticon_df['label']
    train_feat_df = np.load("datasets/train/train_feature.npz")
    train_feat_X = train_feat_df['features']
    train_feat_Y = train_feat_df['label']

    train_text_seq_df = pd.read_csv('datasets/train/train_text_seq.csv')
    valid_text_seq_df = pd.read_csv('datasets/valid/valid_text_seq.csv')

    train_text_seq_X = pd.DataFrame(train_text_seq_df['input_str'])
    train_text_seq_Y = train_text_seq_df['label'].values

    valid_text_seq_X = pd.DataFrame(valid_text_seq_df['input_str'])
    valid_text_seq_Y = valid_text_seq_df['label'].values

    # initialized the training models 
    feature_model = FeatureModel()
    emoticon_model  = EmoticonModel()
    text_model = TextSeqModel()
    best_model = CombinedModel()

    # trained the models
    emoticon_model.train(train_emoticon_X,train_emoticon_Y)
    feature_model.train(train_feat_X, train_feat_Y)
    text_model.train(train_text_seq_X, train_text_seq_Y, valid_text_seq_X, valid_text_seq_Y)
    best_model.train(train_feat_X, train_emoticon_X, train_text_seq_X, train_text_seq_Y)
    
    # then predictioned from trained models
    pred_feat = feature_model.predict(test_feat_X)
    pred_emoticons = emoticon_model.predict(test_emoticon_X)
    pred_text = text_model.predict(test_seq_X)

    # pred_combined is predictions from trained models
    pred_combined = best_model.predict(test_feat_X, test_emoticon_X, test_seq_X)
    
    # saving prediction to corresponding text files
    save_predictions_to_file(pred_feat, "pred_feat.txt")
    save_predictions_to_file(pred_emoticons, "pred_emoticon.txt")
    save_predictions_to_file(pred_text, "pred_text.txt")
    save_predictions_to_file(pred_combined, "pred_combined.txt")
    
    
