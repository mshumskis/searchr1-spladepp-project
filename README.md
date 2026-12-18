# Search-R1 with SPLADE++: Dynamic Top-k Retrieval ##

This repository contains the code and experiment scripts for our Information Retrieval group project. We investigate dynamic retrieval strategies for Search-R1 using SPLADE++ as the retrieval model, including Cluster-based Adaptive Retrieval (CAR) and uncertainty-aware CAR.

The implementation builds upon the Total Recall QA framework.

## Project Components

The main components implemented or adapted for this project are:

Search-R1: Integration of the Search-R1 generation framework into the evaluation pipeline. \
SPLADE++: Sparse retrieval using the naver/splade-cocondenser-ensembledistil model. \
Cluster-based Adaptive Retrieval (CAR): Dynamic selection of the number of retrieved documents. \
Uncertainty-aware CAR: An extension of CAR that incorporates an ambiguity-based adjustment controlled by a configurable strength parameter. \
Evaluation pipeline: Retrieval and generation evaluation using the existing Total Recall QA framework.

## Running experiments
The scripts/ directory contains the experiment launch scripts.

The scripts cover:

Search-R1 with SPLADE++. \
Search-R1 with Cluster-based Adaptive Retrieval. \
Uncertainty-aware CAR with different ambiguity-strength settings. \
A Qwen-based retrieval experiment.

## Acknowledgements

This project builds upon the [Total Recall QA](https://github.com/mahta-r/total-recall-qa) repository. The original evaluation framework and related components are retained and adapted for this project.
