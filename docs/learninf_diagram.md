# Training Pipeline

```mermaid
flowchart LR
  
    %% INPUTS
    
    subgraph INPUTS
        direction TB
        execution[Event logs]
        order[ERP planning data]
        transport[Transport matrix]
    end

   
    %% PROCESSING
    
    subgraph PROCESSING
        direction TB

        dv[Data validation]
        replay[Replay builds training data]

        enrich{Absolute  / relative features?}
        addRelative[Augment relative features]
        onlyBase[Use base features only]

        data[Train & test examples]

        subgraph TRAINING_TASKS
            direction LR
            switch[Switch examples]
            route[Routing examples]
            dispatch[Dispatch examples]
        end

        dv --> replay
        replay --> enrich

        enrich -->|Yes| addRelative
        enrich -->|No| onlyBase

        addRelative --> data
        onlyBase --> data

        data --> switch
        data --> route
        data --> dispatch
    end


   
    %% LEARNING
      subgraph LEARNING
        direction TB

        %% Switch
        st[Switch DT classifier]

        %% Routing
        rt[Routing Ranker]
        rtch[Routing candidate MLP]
        rtcn[Routing candidate GBM]
        routingBest[Best Routing model]

        %% Dispatch
        dt[Dispatch Ranker]
        largeData{Large dataset?}
        dch[Dispatch candidate GBM]
        dchT[Dispatch candidate Transformer]
        dcn[Dispatch challenger MLP-PINN]
        dispatchBest[Best Dispatch model]

        %% Switch path
        st --> routingBest

        %% Routing path
        rt --> rtch
        rt --> rtcn
        rtch --> routingBest
        rtcn --> routingBest

        %% Dispatch path
        dt --> largeData
        largeData -->|Yes| dchT
        largeData -->|No| dch

        dt --> dcn

        dchT --> dispatchBest
        dch --> dispatchBest
        dcn --> dispatchBest

    end


    %% MODEL ARTIFACT
  
    subgraph OUTPUT
        direction TB
        save[Save model artifact bundle]
    end


   
    %% CROSS-STAGE CONNECTIONS
    execution --> dv
    order --> dv
    transport -.-> dv

    switch --> st
    route --> rt
    dispatch --> dt

    routingBest --> save
    dispatchBest --> save
    st --> save
```
