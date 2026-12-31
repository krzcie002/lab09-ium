pipeline {
    agent {
        docker {
            image 'lab08-jenkins-agent:1.0'
        }
    }

    options {
        skipDefaultCheckout(true)
    }

    // Parametr modelu wybierany przy uruchamianiu joba
    parameters {
        string(
            name: 'MODEL_C',
            defaultValue: '1.0',
            description: 'Parametr regularyzacji regresji logistycznej'
        )
    }

    // Konfiguracja pipeline'u ML
    environment {
        DATA_PATH = 'data/wine.csv'
        TEST_SIZE = '0.2'
        RANDOM_SEED = '42'

        MODEL_TYPE = 'logistic_regression'
        MODEL_MAX_ITER = '1000'
        MODEL_C = "${params.MODEL_C}"
        MODEL_SOLVER = 'lbfgs'

        MODEL_PATH = 'model.pkl'
        RESULTS_PATH = 'results/wyniki.txt'
        METRICS_PATH = 'metrics.json'

        MIN_ACCURACY = '0.8'

        // Katalog cache z prawem zapisu dla użytkownika kontenera
        UV_CACHE_DIR = '/tmp/uv-cache'
    }

    stages {

        // Pobranie kodu z repozytorium
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        // Przygotowanie środowiska i instalacja zależności
        stage('Build') {
            steps {
                sh '''
                    uv venv --clear .venv
                    uv pip install --python .venv/bin/python -r requirements.txt
                '''
            }
        }

        // Kontrola formatowania i jakości kodu
        stage('Lint') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"

                    uv run --no-project ruff format --check data_prep.py prepare_data.py train.py evaluate.py tests
                    uv run --no-project ruff check data_prep.py prepare_data.py train.py evaluate.py tests
                '''
            }
        }

        // Testy jednostkowe
        stage('Test') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"
                    export PYTHONPATH="$WORKSPACE"

                    uv run --no-project python -m pytest -v tests/test_data_prep.py
                '''
            }
        }

        // Przygotowanie zbiorów treningowego i testowego
        stage('Data prep') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"
                    export PYTHONPATH="$WORKSPACE"

                    uv run --no-project python prepare_data.py
                '''
            }
        }

        // Trenowanie modelu z parametrem MODEL_C
        stage('Train') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"
                    export PYTHONPATH="$WORKSPACE"

                    uv run --no-project python train.py
                '''
            }
        }

        // Ewaluacja modelu i sprawdzenie progu jakości
        stage('Evaluate') {
            steps {
                sh '''
                    export VIRTUAL_ENV="$WORKSPACE/.venv"
                    export PATH="$VIRTUAL_ENV/bin:$PATH"
                    export PYTHONPATH="$WORKSPACE"

                    uv run --no-project python evaluate.py --min-accuracy "$MIN_ACCURACY"
                '''
            }
        }
    }

    // Archiwizacja tylko wtedy, gdy wszystkie etapy zakończą się sukcesem
    post {
        success {
            archiveArtifacts artifacts: 'model.pkl, metrics.json', fingerprint: true
        }
    }
}