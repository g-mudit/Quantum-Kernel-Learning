import pennylane as qml 
import numpy as np

n_qubits = 2
dev = qml.device("default.qubit",wires=n_qubits) # ==> Our quantum state belongs to 4-dimensional Hilbert space (C^4)


def feature_map(x):

    # Repeat the encoding twice
    for _ in range(2):

        # Hadamard layer
        for i in range(n_qubits):
            qml.Hadamard(wires=i)

        # Single-qubit phase encoding
        for i in range(n_qubits):
            qml.RZ(-2 * x[i], wires=i)

        # Two-qubit interaction
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):

                angle = 2 * (np.pi - x[i]) * (np.pi - x[j])

                qml.IsingZZ(-angle, wires=[i, j])


# def feature_map(x):
#     for i in range(n_qubits):
#         qml.Hadamard(wires=i)
#         qml.RZ(2*x[i],wires=i)

#     qml.IsingZZ(2*(np.pi-x[0])*(np.pi-x[1]),wires=[0,1])


@qml.qnode(dev)
def quantum_kernel_circuit(x,z):
    feature_map(z)
    qml.adjoint(feature_map)(x)

    return qml.probs(wires=range(n_qubits))


def quantum_kernel(x,z):
    probabilities = quantum_kernel_circuit(x,z)
    return probabilities[0]


def kernel_matrix(X1,X2):
    K = np.zeros((len(X1),len(X2)))

    for i,x in enumerate(X1):
        for j,z in enumerate(X2):
            K[i,j] = quantum_kernel(x,z)
    return K 

