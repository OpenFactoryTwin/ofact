TRAIN = False
WEIGHTS_LIST = []
Validation_Value = False
OPTIMIZER_LIST = []
N_sa_list = [{}]
FAILED_LIST = []
NEGOTIATION_LIST = []
LOSS = []
ANSWER = []


def get_train():
    return TRAIN


def get_weights():
    return WEIGHTS_LIST


def get_validation():
    return Validation_Value


def get_optimiser():
    return OPTIMIZER_LIST


def get_n_sa_list():
    return N_sa_list


def get_failed_list():
    return FAILED_LIST


def get_negotiation_list():
    return NEGOTIATION_LIST


def get_loss_list():
    return LOSS


def get_answer():
    return ANSWER


def set_train(train):
    global TRAIN
    TRAIN = train


def set_weights(weights):
    global WEIGHTS_LIST
    WEIGHTS_LIST = weights


def set_validation(vali_value):
    global Validation_Value
    Validation_Value = vali_value


def set_optimiser(optimiser):
    global OPTIMIZER_LIST
    OPTIMIZER_LIST = optimiser


def set_n_sa_list(n_sa_list):
    global N_sa_list
    N_sa_list = n_sa_list


def set_failed_list(failed_list):
    global FAILED_LIST
    FAILED_LIST = failed_list


def set_negotiation_list(negotiation_list):
    global NEGOTIATION_LIST
    NEGOTIATION_LIST = negotiation_list


def set_loss_list(loss_list):
    global LOSS
    LOSS = loss_list


def set_answer(answer):
    global ANSWER
    ANSWER = answer
