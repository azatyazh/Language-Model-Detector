from optparse import OptionParser
import os, logging, re
import collections
import numpy as np


def preprocess(line):
    ## the end of the line
    line = line.rstrip()
    ## lower case
    line = line.lower()
    ## remove everything except characters and white space
    line = re.sub("[^a-z ]", '', line)

    tokens = line.split()
    ## update this when working with trigrams
    ## you can also change the preprocessing (keep numbers, do not lower case, etc.)
    tokens = ['$'+token+'$' for token in tokens]
    
    return tokens


def create_model(path):
    ## unigrams will return 0 if the key doesn't exist
    unigrams = collections.defaultdict(int)
    ## and then you have to figure out what bigrams will return
    bigrams = collections.defaultdict(lambda: collections.defaultdict(int))

    f = open(path, 'r',  encoding="utf8")
    ## You shouldn't visit a token more than once
    for l in f.readlines():
        tokens = preprocess(l)
        
        if len(tokens) == 0:
            continue
        for token in tokens:

    
    ########################################

            #count unigrams individual 
            for char in token:
                unigrams[char] += 1

            #count bigrams together
            for i in range(len(token) - 1):
                first_character = token[i]
                second_character= token[i + 1]
                bigrams[first_character][second_character] += 1
    f.close()
    
    ## Update the counts for unigrams and bigrams
    ######################################## 


    vocab_size = 27 
    
    #or len(unigrams)

    #print("unigrams: {}".format(unigrams))
    ## After calculating the counts, calculate the smoothed log probabilities
    # here, prob['a']['b'] means probability of 'a' given 'b', prob['a']['b'] = count('ba')/count('b')
    
    prob = collections.defaultdict(lambda: collections.defaultdict(int))     
    all_chars=list(unigrams.keys())
    
    #wrong
    #all_chars = "".join([k for k in unigrams.keys()]) #or all_chars = 'abcdefghizklmnopqrstuvwxyz$'
    #print("all_chars: {}".format(all_chars))
    
    
    for c1 in all_chars:
        for c2 in all_chars:
            prob[c1][c2] = np.log( (bigrams[c1][c2]+1)/(unigrams[c1] + 27) )
    
    #print("prob: {}".format(prob))
    ## return the actual model   

    
    #for c in ['a', 'w']:
    #    print ("============================================================")
    #    print ("Count of %4s in %s: %6s\t(from unigrams dictionary, before calculating the smoothed log probabilities)" % ("'"+c+"'", path, unigrams[c]))
    #    counts = 0
    #    for c2 in bigrams[c]:
    #        print ("Count of %s%s in %s: %6s\t(from bigrams  dictionary, before calculating the smoothed log probabilities)" % ("'"+c, c2+"'", path, bigrams[c][c2]))
    #        counts += bigrams[c][c2]
    #    print ("============================================================")
    #    # This assert statment will abort the execution unless the count of c equals the sum of the counts of all bigrams that start with c
    #    # When you are developing, adding this kind of asserts may help you catching bugs early.
    #    assert unigrams[c] == counts        
    
    return prob

def predict(file, model_en, model_es):
    
    #if language == "en": model = model_en
    #else: model = model_es
    
    prediction = None
    prob_en = 0.0
    prob_es = 0.0

    f = open(file, 'r',  encoding="utf8")

    ## You shouldn't visit a token more than once
    
    
    ########################################

    for l in f.readlines():
        tokens = preprocess(l)

        if len(tokens) == 0:
            continue

        for token in tokens: 

            #calc probability of each bigram in token
            for i in range(len(token) - 1):
                first_char = token[i]
                second_char = token[i + 1]
                
                # adding log prob english model
                if first_char in model_en and second_char in model_en[first_char]:
                    prob_en += model_en[first_char][second_char]
                else:
                    # if bigram not found
                    prob_en += np.log(1e-10) #not sure about this part
                
                if first_char in model_es and second_char in model_es[first_char]:
                    prob_es += model_es[first_char][second_char]
                else:
                    #if bigram not found
                    prob_es += np.log(1e-10)
    
    f.close()


    prediction = "English" if prob_en > prob_es else "Spanish"    
    return prediction


def main(en_tr, es_tr, folder_te):

    ##  creating a model for English with en_tr
    model_en = create_model(en_tr)

    ## creating a model for Spanish with es_tr
    model_es = create_model(es_tr)

    ##loop through all the files in folder_te and print prediction
    folder = os.path.join(folder_te, "en")
    print ("Prediction for English documents in test:")
    for f in os.listdir(folder):
        f_path =  os.path.join(folder, f)
        print ("%s\t%s" % (f, predict(f_path, model_en, model_es)))        
        
    
    folder = os.path.join(folder_te, "es")
    print ("\nPrediction for Spanish documents in test:")
    for f in os.listdir(folder):
        f_path =  os.path.join(folder, f)
        print ("%s\t%s" % (f, predict(f_path, model_en, model_es)))

        
if __name__ == "__main__":

    usage = "usage: %prog [options] EN_TR ES_TR FOLDER_TE"
    parser = OptionParser(usage=usage)

    parser.add_option("-d", "--debug", action="store_true",
                      help="turn on debug mode")

    (options, args) = parser.parse_args()
    if len(args) != 3:
        parser.error("Please provide required arguments")

    if options.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.CRITICAL)

    main(args[0], args[1], args[2])
