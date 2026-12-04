# Inference Pipeline

```mermaid
flowchart LR

    %% INPUTS
    subgraph INPUTS
        direction TB
        input[Raw Excel input]
        bundle[Trained model artifact bundle]
    end

    %% PROCESSING
    subgraph PROCESSING
        direction TB

        validation[Data validation]

        replay[Replay build evaluation set]

        enrich{Absolute / relative features?}
        addRelative[Augment relative features]
        onlyBase[Use base features only]

        features[Evaluation Set]

        featureCheck{Feature, Drift, conformity?}

        validation --> replay
        replay --> enrich

        enrich -->|Yes| addRelative
        enrich -->|No| onlyBase

        addRelative --> features
        onlyBase --> features

        features --> featureCheck
    end


    %% INFERENCE
    subgraph INFERENCE
        direction TB

        switchModel[Switch DT classifier]
        routingModel[Best Routing model]
        dispatchModel[Best Dispatch model]

        switchPrediction[Switch prediction]
        routingPrediction[Routing prediction]
        dispatchPrediction[Dispatch prediction]

        switchModel --> switchPrediction
        routingModel --> routingPrediction
        dispatchModel --> dispatchPrediction
    end

    %% OUTPUT
    subgraph OUTPUT
        direction TB

        prediction[Inference prediction]
        json[JSON output]

        prediction --> json
    end


    %% CROSS-STAGE CONNECTIONS
    input --> validation
    bundle --> switchModel
    bundle --> routingModel
    bundle --> dispatchModel

    featureCheck -->|Valid| switchModel
    featureCheck -->|Valid| routingModel
    featureCheck -->|Valid| dispatchModel

    featureCheck -->|Invalid| error[Return feature conformity error]

    switchPrediction --> prediction
    routingPrediction --> prediction
    dispatchPrediction --> prediction
```
