import numpy as np
import time


# ============================================================
# 1) FUNCIONES AUXILIARES
# ============================================================

def safe_inverse(matrix):
    """
    Intenta invertir una matriz.
    Si la matriz es singular, retorna None.
    """
    try:
        inv_m = np.linalg.inv(matrix)
        if np.all(np.isfinite(inv_m)):
            return inv_m
        return None
    except np.linalg.LinAlgError:
        return None


def generate_sign_matrices(n):
    """
    Genera las matrices T del código MATLAB con valores -1 y 1.

    En el MATLAB original:
        z = 2^((2*n)-1)
    y no 2^(n^2), aunque también calcula vertices = 2^(n^2).

    Aquí se respeta esa lógica del archivo original.
    """
    z = 2 ** ((2 * n) - 1)
    T_list = []

    for k in range(z):
        # binario sin prefijo 0b
        bits = bin(k)[2:]

        # completar con ceros a la izquierda hasta n^2
        bits = bits.zfill(n * n)

        # convertir a vector de enteros
        values = np.array([int(b) for b in bits], dtype=int)

        # cambiar 0 -> -1, dejar 1 -> 1
        values = np.where(values == 0, -1, 1)

        # convertir a matriz n x n
        T = values.reshape((n, n))

        # en el MATLAB, la última matriz se fuerza a unos
        if k == z - 1:
            T = np.ones((n, n), dtype=int)

        T_list.append(T)

    return T_list


def generate_vertex_matrices(M_inf, M_sup, use_interval=True):
    """
    Genera matrices vértice a partir de M_inf y M_sup.

    Si use_interval=True:
        M = M_inf + selector * (M_sup - M_inf)
    donde selector es 0 o 1 según el signo de T.

    Dado que el MATLAB usa:
        M_inf + T(i,j)*P(i,j)
    de forma ambigua dentro del bucle,
    aquí se interpreta de forma más consistente:
        - si T(i,j) = -1 => se toma el valor inferior
        - si T(i,j) =  1 => se toma el valor superior

    Esto produce verdaderas matrices vértice.
    """
    n = M_inf.shape[0]
    T_list = generate_sign_matrices(n)
    vertices = []

    P = M_sup - M_inf

    for T in T_list:
        V = np.array(M_inf, dtype=float)

        for i in range(n):
            for j in range(n):
                if T[i, j] == 1:
                    V[i, j] = M_inf[i, j] + P[i, j]
                else:
                    V[i, j] = M_inf[i, j]

        vertices.append(V)

    return vertices, T_list


def analyze_vertices(name, M_inf, M_sup):
    """
    Genera matrices vértice, intenta invertirlas y reporta resultado.
    """
    vertices, T_list = generate_vertex_matrices(M_inf, M_sup)
    inverses = []
    all_full_rank = True

    print(f"\n--- Analizando matriz {name} ---")
    print(f"Número de matrices T generadas: {len(T_list)}")

    for idx, V in enumerate(vertices, start=1):
        rank_v = np.linalg.matrix_rank(V)
        inv_v = safe_inverse(V)

        if inv_v is None:
            print(f"Matriz vértice {name} #{idx}: NO invertible")
            all_full_rank = False
        else:
            print(f"Matriz vértice {name} #{idx}: invertible, rango = {rank_v}")
            inverses.append(inv_v)

    return {
        "vertices": vertices,
        "inverses": inverses,
        "all_full_rank": all_full_rank
    }


# ============================================================
# 2) ENTRADA DE DATOS
# ============================================================

# Puedes escribir los vectores manualmente:
# x_inf = np.array([valor1, valor2, valor3], dtype=float)
# x_sup = np.array([valor1, valor2, valor3], dtype=float)

# O dejar la entrada por consola:
x_inf = np.array(
    list(map(float, input("Ingrese el vector inferior x_inf (3 valores separados por espacio): ").split())),
    dtype=float
)
x_sup = np.array(
    list(map(float, input("Ingrese el vector superior x_sup (3 valores separados por espacio): ").split())),
    dtype=float
)

if len(x_inf) != 3 or len(x_sup) != 3:
    raise ValueError("Los vectores x_inf y x_sup deben tener exactamente 3 componentes.")

# Variables equivalentes al MATLAB
x011_inf, x021_inf, x031_inf = x_inf
x012_sup, x022_sup, x032_sup = x_sup

x0_sys_inf = np.array([x011_inf, x021_inf, x031_inf], dtype=float)
x0_sys_sup = np.array([x012_sup, x022_sup, x032_sup], dtype=float)


# ============================================================
# 3) PARÁMETROS FÍSICOS DEL SISTEMA
# ============================================================

# Parámetros del ducto y del fluido definidos en el archivo MATLAB
L = 132.56
d = 0.0635
Ar = np.pi * (d ** 2) / 4
Af = Ar / 100
v = 1284
Cf = 0.001129
Qin = v * Ar
a1 = 8.4945e-2
a2 = (v ** 2) / a1
sigma_1 = np.sqrt(2 * 9.81) * Af * Cf
f = 0.00181076
miu = 21.997
z1 = 20

Hin = 11
Hout = 5

theta_1 = a1 / z1
theta_2 = a2 / z1
theta_3 = a1 / (L - z1)
theta_4 = theta_2 * sigma_1

alpha = theta_1 / miu
gama = theta_4 / theta_2
phi = theta_3 / theta_2
F = miu / theta_3

theta_11 = 1 / z1
theta_12_inf = sigma_1 / np.sqrt(x_inf[0])
theta_12_sup = sigma_1 / np.sqrt(x_sup[0])
gamma_theta = L - (theta_1 ** -1)


# ============================================================
# 4) CONSTRUCCIÓN DE MATRICES A, B, C, D
# ============================================================

# Matrices A_inf y A_sup tomadas del modelo linealizado del archivo
A_inf = np.array([
    [-2 * miu * x_inf[0],         -a1 * theta_11,                 0],
    [ a2 * theta_11,              -a2 * theta_11 * theta_12_inf / 2,   -a2 * theta_11],
    [ 0,                           a1 / gamma_theta,             -2 * miu * x_inf[2]]
], dtype=float)

A_sup = np.array([
    [-2 * miu * x_sup[0],         -a1 * theta_11,                 0],
    [ a2 * theta_11,              -a2 * theta_11 * theta_12_sup / 2,   -a2 * theta_11],
    [ 0,                           a1 / gamma_theta,             -2 * miu * x_sup[2]]
], dtype=float)

# Matriz B y matrices C, D
B = np.array([
    [11 * a1 * theta_1, 0],
    [0,                 0],
    [0,                -5 * sigma_1 / gamma_theta]
], dtype=float)

C = np.array([
    [1, 0, 0],
    [0, 0, 1]
], dtype=float)

D = np.array([
    [0, 0],
    [0, 0]
], dtype=float)

# En el MATLAB se forman B_v = B'B y C_v = CC'
B_v = B.T @ B
C_v = C @ C.T


# ============================================================
# 5) DEFINICIÓN DE INTERVALOS PARA B_v Y C_v
# ============================================================

# En el archivo MATLAB:
# delta_Bt = 1e-5 * ones(length(B_v))
# delta_Ct = 0.1  * ones(length(C_v))
# y luego se crean B_vinf/B_vsup y C_vinf/C_vsup. :contentReference[oaicite:2]{index=2}

delta_Bt = 1e-5 * np.ones_like(B_v)
delta_Ct = 0.1 * np.ones_like(C_v)

B_vinf = B_v - delta_Bt
B_vsup = B_v + delta_Bt

C_vinf = C_v - delta_Ct
C_vsup = C_v + delta_Ct


# ============================================================
# 6) ANÁLISIS DE MATRICES VÉRTICE
# ============================================================

start_time = time.time()

result_A = analyze_vertices("A", A_inf, A_sup)
result_B = analyze_vertices("B", B_vinf, B_vsup)
result_C = analyze_vertices("C", C_vinf, C_vsup)


# ============================================================
# 7) VERIFICACIÓN FINAL
# ============================================================

if result_A["all_full_rank"] and result_B["all_full_rank"] and result_C["all_full_rank"]:
    print("\nTodas las matrices vértice asociadas a A, B y C son de rango pleno.")
else:
    print("\nExisten matrices vértice que no son de rango pleno.")

elapsed_time = time.time() - start_time
print(f"\nEl tiempo de computación del algoritmo fue: {elapsed_time:.6f} segundos")


# ============================================================
# 8) IMPRESIÓN OPCIONAL DE RESULTADOS
# ============================================================

print("\nA_inf =\n", A_inf)
print("\nA_sup =\n", A_sup)
print("\nB =\n", B)
print("\nC =\n", C)
print("\nD =\n", D)
print("\nB_v =\n", B_v)
print("\nC_v =\n", C_v)

#Test no invetibilidad
#Ingrese el vector inferior x_inf (3 valores separados por espacio): 0 0 0
##Ingrese el vector superior x_sup (3 valores separados por espacio): -1 0 -1