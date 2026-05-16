import tensorflow as tf
from tensorflow.keras import layers
from tfx.components.trainer.fn_args_utils import FnArgs
import tensorflow_transform as tft

LABEL_KEY = 'class'

def transformed_name(key):
    return key + "_xf"

FEATURE_KEYS = [
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat"
]

def gzip_reader_fn(filenames):
    return tf.data.TFRecordDataset(
        filenames,
        compression_type='GZIP'
    )

def input_fn(file_pattern, tf_transform_output, num_epochs, batch_size):

    transformed_feature_spec = (
        tf_transform_output.transformed_feature_spec().copy()
    )

    dataset = tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=transformed_feature_spec,
        reader=gzip_reader_fn,
        num_epochs=num_epochs,
        label_key=transformed_name(LABEL_KEY)
    )

    return dataset

def build_model():

    inputs = {}
    encoded_features = []

    for feature_name in FEATURE_KEYS:

        input_layer = tf.keras.Input(
            shape=(1,),
            name=transformed_name(feature_name),
            dtype=tf.float32
        )

        inputs[transformed_name(feature_name)] = input_layer
        encoded_features.append(input_layer)

    concat = layers.concatenate(encoded_features)

    x = layers.Dense(64, activation='relu')(concat)
    x = layers.Dense(32, activation='relu')(x)

    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

def _get_serve_tf_examples_fn(model, tf_transform_output):

    model.tft_layer = tf_transform_output.transform_features_layer()

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples):

        feature_spec = tf_transform_output.raw_feature_spec()

        feature_spec.pop(LABEL_KEY)

        parsed_features = tf.io.parse_example(
            serialized_tf_examples,
            feature_spec
        )

        transformed_features = model.tft_layer(parsed_features)

        return model(transformed_features)

    return serve_tf_examples_fn

def run_fn(fn_args: FnArgs):

    tf_transform_output = tft.TFTransformOutput(
        fn_args.transform_output
    )

    train_dataset = input_fn(
        fn_args.train_files,
        tf_transform_output,
        num_epochs=10,
        batch_size=32
    )

    eval_dataset = input_fn(
        fn_args.eval_files,
        tf_transform_output,
        num_epochs=10,
        batch_size=32
    )

    model = build_model()

    model.fit(
        train_dataset,
        validation_data=eval_dataset,
        epochs=10
    )

    signatures = {
        'serving_default':
            _get_serve_tf_examples_fn(
                model,
                tf_transform_output
            ).get_concrete_function(
                tf.TensorSpec(
                    shape=[None],
                    dtype=tf.string,
                    name='examples'
                )
            )
    }

    model.save(
        fn_args.serving_model_dir,
        save_format='tf',
        signatures=signatures
    )
