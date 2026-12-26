using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using BayesianOptimization.Scripts;
using UnityEditor;
using UnityEditorInternal;
using UnityEngine;

namespace BayesianOptimization.Editor
{
    [CustomEditor(typeof(BoForUnityManager))]
    public class BoForUnityManagerEditor : UnityEditor.Editor
    {
        private string originalUploadURL;
        private string originalGroupName;
        private string originalDownloadURLGroup;
        private string originalLongitudinalName;
        private string originalDownloadURLLongitudinal;
        private string originalLockFileName;
        private string originalDownloadURLLock;

        private SerializedProperty outputTextProp;
        private SerializedProperty loadingObjProp;
        private SerializedProperty nextButtonProp;
        //private SerializedProperty endSimProp;
        private SerializedProperty welcomePanelProp;
        private SerializedProperty optimizerStatePanelProp;
        private SerializedProperty progressTextProp;
        private SerializedProperty localPythonProp;
        private SerializedProperty pythonPathProp;

        private SerializedProperty nSamplingIterProp;
        private SerializedProperty nOptimizationIterProp;

        private SerializedProperty batchSizeProp;
        private SerializedProperty numRestartsProp;
        private SerializedProperty rawSamplesProp;
        private SerializedProperty mcSamplesProp;
        private SerializedProperty seedProp;
        private SerializedProperty warmStartProp;
        private SerializedProperty perfectRatingActiveProp;
        private SerializedProperty perfectRatingInInitialRoundsProp;
        private SerializedProperty initialParametersDataPathProp;
        private SerializedProperty initialObjectivesDataPathProp;
        private SerializedProperty warmStartObjectiveFormatProp;
        private SerializedProperty optimizerBackendProp;
        private SerializedProperty goalWeightingProp;
        private SerializedProperty modelLibraryProp;
        private SerializedProperty botorchKernelPresetProp;
        private SerializedProperty cabopObjectiveModeProp;
        private SerializedProperty cabopUseCostAwareAcquisitionProp;
        private SerializedProperty cabopUpdateRuleProp;
        private SerializedProperty cabopEnableCostBudgetProp;
        private SerializedProperty cabopMaxCumulativeCostProp;
        private SerializedProperty cabopGroupCostsProp;
        private SerializedProperty metaSourceDirProp;
        private SerializedProperty metaRequireSourcesProp;
        private SerializedProperty metaWeightModeProp;
        private SerializedProperty metaRhoProp;
        private SerializedProperty metaTargetWeightProp;
        private SerializedProperty metaWarmupItersProp;
        private SerializedProperty metaDecayStartIterProp;
        private SerializedProperty metaDecayRateProp;
        private SerializedProperty dboSpatialKernelProp;
        private SerializedProperty dboAlphaParameterizationProp;
        private SerializedProperty dboInitialAlphaProp;
        private SerializedProperty dboExplorationRatioProp;
        private SerializedProperty dboAcquisitionTimeOffsetProp;
        private SerializedProperty dboValidationEveryProp;
        private SerializedProperty dboValidationConfidenceProp;
        private SerializedProperty dboValidationVisitedOnlyProp;
        private SerializedProperty dboStationaryBaselineProp;
        private SerializedProperty contextualOptimizationProp;
        private SerializedProperty contextEmbeddingSourceProp;
        private SerializedProperty currentContextKeyProp;
        private SerializedProperty normalizeContextEmbeddingsProp;
        private SerializedProperty contextEmbeddingModelProp;
        private SerializedProperty contextEmbeddingPretrainedProp;
        private SerializedProperty contextsProp;
        private SerializedProperty iterationAdvanceModeProp;
        private SerializedProperty automaticAdvanceDelaySecProp;
        private SerializedProperty reloadSceneOnIterationAdvanceProp;
        private SerializedProperty enableFinalDesignRoundProp;
        private SerializedProperty finalDesignDistanceEpsilonProp;
        private SerializedProperty finalDesignMaximinEpsilonProp;
        private SerializedProperty finalDesignAggressionEpsilonProp;

        private SerializedProperty totalIterationsProp;

        private SerializedProperty userIdProp;
        private SerializedProperty conditionIdProp;
        private SerializedProperty groupIdProp;
        private SerializedProperty enablePriorSliderRatingHintProp;
        private SerializedProperty priorSliderRatingHintAlphaProp;

        private ReorderableList parameterList;
        private ReorderableList objectiveList;

        private string initDataPath;
        private static readonly string[] WarmStartObjectiveFormatOptions =
            { "auto", "raw", "normalized_max", "normalized_native" };

        private SerializedProperty enableSamplingEditProp;

        private void OnEnable()
        {
            SerializedProperty parametersProperty = serializedObject.FindProperty("parameters");
            // Initialize your ReorderableList and set the elementHeightCallback
            parameterList = new ReorderableList(serializedObject, serializedObject.FindProperty("parameters"), true, true, true, true)
            {
                drawElementCallback = DrawParameterListItems,
                elementHeightCallback = GetParameterListItemHeight
            };
            parameterList.drawHeaderCallback = (Rect rect) => EditorGUI.LabelField(rect, "Parameters");

            SerializedProperty objectivesProperty = serializedObject.FindProperty("objectives");
            objectiveList = new ReorderableList(serializedObject, objectivesProperty, true, true, true, true);
            objectiveList.drawHeaderCallback = (Rect rect) => EditorGUI.LabelField(rect, "Objectives");
            objectiveList.drawElementCallback = DrawObjectiveListItems;
            objectiveList.elementHeightCallback = GetObjectiveElementHeight;

            outputTextProp = serializedObject.FindProperty("outputText");
            loadingObjProp = serializedObject.FindProperty("loadingObj");
            nextButtonProp = serializedObject.FindProperty("nextButton");
            welcomePanelProp = serializedObject.FindProperty("welcomePanel");
            optimizerStatePanelProp = serializedObject.FindProperty("optimizerStatePanel");
            progressTextProp = serializedObject.FindProperty("progressText");
            localPythonProp = serializedObject.FindProperty("localPython");
            pythonPathProp = serializedObject.FindProperty("pythonPath");
            //endSimProp = serializedObject.FindProperty("endOfSimulation");

            nSamplingIterProp = serializedObject.FindProperty("numSamplingIterations");
            nOptimizationIterProp = serializedObject.FindProperty("numOptimizationIterations");

            batchSizeProp = serializedObject.FindProperty("batchSize");
            numRestartsProp = serializedObject.FindProperty("numRestarts");
            rawSamplesProp = serializedObject.FindProperty("rawSamples");
            mcSamplesProp = serializedObject.FindProperty("mcSamples");
            seedProp = serializedObject.FindProperty("seed");
            warmStartProp = serializedObject.FindProperty("warmStart");
            perfectRatingActiveProp = serializedObject.FindProperty("perfectRatingActive");
            perfectRatingInInitialRoundsProp = serializedObject.FindProperty("perfectRatingInInitialRounds");
            initialParametersDataPathProp = serializedObject.FindProperty("initialParametersDataPath");
            initialObjectivesDataPathProp = serializedObject.FindProperty("initialObjectivesDataPath");
            warmStartObjectiveFormatProp = serializedObject.FindProperty("warmStartObjectiveFormat");
            optimizerBackendProp = serializedObject.FindProperty("optimizerBackend");
            goalWeightingProp = serializedObject.FindProperty("goalWeighting");
            modelLibraryProp = serializedObject.FindProperty("modelLibrary");
            botorchKernelPresetProp = serializedObject.FindProperty("botorchKernelPreset");
            cabopObjectiveModeProp = serializedObject.FindProperty("cabopObjectiveMode");
            cabopUseCostAwareAcquisitionProp = serializedObject.FindProperty("cabopUseCostAwareAcquisition");
            cabopUpdateRuleProp = serializedObject.FindProperty("cabopUpdateRule");
            cabopEnableCostBudgetProp = serializedObject.FindProperty("cabopEnableCostBudget");
            cabopMaxCumulativeCostProp = serializedObject.FindProperty("cabopMaxCumulativeCost");
            cabopGroupCostsProp = serializedObject.FindProperty("cabopGroupCosts");
            metaSourceDirProp = serializedObject.FindProperty("metaSourceDir");
            metaRequireSourcesProp = serializedObject.FindProperty("metaRequireSources");
            metaWeightModeProp = serializedObject.FindProperty("metaWeightMode");
            metaRhoProp = serializedObject.FindProperty("metaRho");
            metaTargetWeightProp = serializedObject.FindProperty("metaTargetWeight");
            metaWarmupItersProp = serializedObject.FindProperty("metaWarmupIters");
            metaDecayStartIterProp = serializedObject.FindProperty("metaDecayStartIter");
            metaDecayRateProp = serializedObject.FindProperty("metaDecayRate");
            dboSpatialKernelProp = serializedObject.FindProperty("dboSpatialKernel");
            dboAlphaParameterizationProp = serializedObject.FindProperty("dboAlphaParameterization");
            dboInitialAlphaProp = serializedObject.FindProperty("dboInitialAlpha");
            dboExplorationRatioProp = serializedObject.FindProperty("dboExplorationRatio");
            dboAcquisitionTimeOffsetProp = serializedObject.FindProperty("dboAcquisitionTimeOffset");
            dboValidationEveryProp = serializedObject.FindProperty("dboValidationEvery");
            dboValidationConfidenceProp = serializedObject.FindProperty("dboValidationConfidence");
            dboValidationVisitedOnlyProp = serializedObject.FindProperty("dboValidationVisitedOnly");
            dboStationaryBaselineProp = serializedObject.FindProperty("dboStationaryBaseline");
            contextualOptimizationProp = serializedObject.FindProperty("contextualOptimization");
            contextEmbeddingSourceProp = serializedObject.FindProperty("contextEmbeddingSource");
            currentContextKeyProp = serializedObject.FindProperty("currentContextKey");
            normalizeContextEmbeddingsProp = serializedObject.FindProperty("normalizeContextEmbeddings");
            contextEmbeddingModelProp = serializedObject.FindProperty("contextEmbeddingModel");
            contextEmbeddingPretrainedProp = serializedObject.FindProperty("contextEmbeddingPretrained");
            contextsProp = serializedObject.FindProperty("contexts");
            iterationAdvanceModeProp = serializedObject.FindProperty("iterationAdvanceMode");
            automaticAdvanceDelaySecProp = serializedObject.FindProperty("automaticAdvanceDelaySec");
            reloadSceneOnIterationAdvanceProp = serializedObject.FindProperty("reloadSceneOnIterationAdvance");
            enableFinalDesignRoundProp = serializedObject.FindProperty("enableFinalDesignRound");
            finalDesignDistanceEpsilonProp = serializedObject.FindProperty("finalDesignDistanceEpsilon");
            finalDesignMaximinEpsilonProp = serializedObject.FindProperty("finalDesignMaximinEpsilon");
            finalDesignAggressionEpsilonProp = serializedObject.FindProperty("finalDesignAggressionEpsilon");

            totalIterationsProp = serializedObject.FindProperty("totalIterations");

            userIdProp = serializedObject.FindProperty("userId");
            conditionIdProp = serializedObject.FindProperty("conditionId");
            groupIdProp = serializedObject.FindProperty("groupId");
            enablePriorSliderRatingHintProp = serializedObject.FindProperty("enablePriorSliderRatingHint");
            priorSliderRatingHintAlphaProp = serializedObject.FindProperty("priorSliderRatingHintAlpha");

            initDataPath = Path.Combine(Application.dataPath, "StreamingAssets", "BOData", "InitData");

            enableSamplingEditProp = serializedObject.FindProperty("enableSamplingEdit");
    }

        public override void OnInspectorGUI()
        {
            serializedObject.Update();

            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(2));
            // Draw Parameter and Objective Lists first
            parameterList.DoLayoutList();
            EditorGUILayout.Space();
            objectiveList.DoLayoutList();
            DrawConfigurationErrors();

            DrawSettingsConfiguration();

            serializedObject.ApplyModifiedProperties();
        }

        // Errors the launcher refuses to start with (BoConfigValidator), shown where keys and bounds are edited.
        private void DrawConfigurationErrors()
        {
            var manager = target as BoForUnityManager;
            if (manager == null)
                return;

            foreach (string error in BoConfigValidator.GetErrors(manager))
                EditorGUILayout.HelpBox(error, MessageType.Error);
        }

        private void DrawSettingsConfiguration()
        {
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));

            // ── Python Settings ─────────────────────────────────────────────────────
            EditorGUILayout.LabelField("Python Settings", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(serializedObject.FindProperty("port"), new GUIContent("Optimizer TCP Port"));
            var localPyLabel = new GUIContent("Manually Installed Python",
                "Use this Python interpreter instead of searching for an installed Python 3.13.");
            EditorGUILayout.PropertyField(localPythonProp, localPyLabel);
            EditorGUILayout.Space();

            if (localPythonProp.boolValue)
            {
                EditorGUILayout.PropertyField(pythonPathProp, new GUIContent("Path of Python Executable:"));
                EditorGUILayout.LabelField(
                    "Ensure a valid path for your OS (Windows/macOS differ).",
                    EditorStyles.helpBox
                );
            }

            // ── Study Settings ──────────────────────────────────────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Study Settings", EditorStyles.boldLabel);

            if (string.IsNullOrEmpty(userIdProp.stringValue)) userIdProp.stringValue = "-1";
            if (string.IsNullOrEmpty(conditionIdProp.stringValue)) conditionIdProp.stringValue = "-1";
            if (string.IsNullOrEmpty(groupIdProp.stringValue)) groupIdProp.stringValue = "-1";

            EditorGUILayout.PropertyField(userIdProp);
            EditorGUILayout.PropertyField(conditionIdProp);
            EditorGUILayout.PropertyField(groupIdProp);
            EditorGUILayout.LabelField("Default values for userID, conditionID and groupID are -1.", EditorStyles.helpBox);

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Questionnaire Prior Rating Hint", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(
                enablePriorSliderRatingHintProp,
                new GUIContent(
                    "Show Prior Rating Hint",
                    "Show a subtle marker on questionnaire sliders and Likert (linear scale) items indicating the participant's rating from the previous completed iteration."
                )
            );
            if (enablePriorSliderRatingHintProp.boolValue)
            {
                EditorGUILayout.Slider(
                    priorSliderRatingHintAlphaProp,
                    0.05f,
                    0.45f,
                    new GUIContent(
                        "Hint Opacity",
                        "Lower opacity reduces bias while still making the prior rating visible."
                    )
                );
                EditorGUILayout.LabelField(
                    "The hint is visual-only. It does not prefill slider/Likert answers and does not count as an answer.",
                    EditorStyles.helpBox
                );
            }

            // ── Problem Setup (not hyperparameters) ─────────────────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Problem Setup", EditorStyles.boldLabel);
            EditorGUILayout.LabelField("Design Parameters (d)", parameterList.count.ToString(CultureInfo.InvariantCulture), EditorStyles.boldLabel);
            EditorGUILayout.LabelField("Design Objectives (m)", objectiveList.count.ToString(CultureInfo.InvariantCulture), EditorStyles.boldLabel);

            // ── Optimizer Backend / CABOP ──────────────────────────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Optimizer Backend", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(
                optimizerBackendProp,
                new GUIContent(
                    "Backend",
                    "Choose BoTorch (bo.py/mobo.py), CABOP (cost-aware backend), MetaTAF " +
                    "(multi-objective Meta-BO that transfers from population models of prior runs), " +
                    "or DBO (dynamic BO for a single objective that drifts during the session)."
                )
            );

            bool useCabop = (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                            BoForUnityManager.OptimizerBackend.CABOP;
            bool useMetaTaf = (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                              BoForUnityManager.OptimizerBackend.MetaTAF;
            bool useDbo = (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                          BoForUnityManager.OptimizerBackend.DBO;
            if (!useCabop && !useDbo)
            {
                // CABOP keeps its vendored optimizer; DBO always runs on botorch-rust.
                EditorGUILayout.PropertyField(
                    modelLibraryProp,
                    new GUIContent(
                        "Model Library",
                        "BoTorch (default), BotorchRust (botorch-rust: BoTorch's API in Rust, several times " +
                        "faster per suggestion; install it into the optimizer's Python first) or Auto (botorch-rust " +
                        "when installed, otherwise BoTorch). Keep it fixed within a study."
                    )
                );
                if ((BoForUnityManager.ModelLibrary)modelLibraryProp.enumValueIndex !=
                    BoForUnityManager.ModelLibrary.BoTorch)
                {
                    EditorGUILayout.HelpBox(
                        "Runs that the installed botorch-rust (or openbo, for MetaTAF) cannot handle yet fall " +
                        "back to BoTorch with a console message. Every run records the library it used " +
                        "(RunInfo.json / MetaRunState.json). " +
                        "See README 8.16.",
                        MessageType.Info
                    );
                }

                if (!useMetaTaf && botorchKernelPresetProp != null && !contextualOptimizationProp.boolValue)
                {
                    EditorGUILayout.PropertyField(
                        botorchKernelPresetProp,
                        new GUIContent(
                            "GP Kernel Preset",
                            "Default preserves stock SingleTaskGP behaviour. Matern32DimScaledArd (sqrt(d) lengthscale " +
                            "prior), Matern32Iso (3-parameter isotropic), and SharedAddInterMatern32 (1D additive + " +
                            "isotropic joint) improve calibration and accuracy on noisy human ratings and d >= 6 spaces."
                        )
                    );
                }
            }

            if (!useCabop && !useDbo && !useMetaTaf)
            {
                EditorGUILayout.PropertyField(
                    goalWeightingProp,
                    new GUIContent(
                        "Goal Weighting",
                        "Optimize the weighted sum of the objectives instead of the Pareto front. Each objective gets a " +
                        "Goal Weight, which SetGoalWeights can change during the study."
                    )
                );
            }

            if (useCabop)
            {
                EditorGUILayout.PropertyField(
                    cabopObjectiveModeProp,
                    new GUIContent(
                        "CABOP Objective Mode",
                        "SingleObjective requires exactly one objective. MultiObjectiveScalarized requires two or more objectives."
                    )
                );
                EditorGUILayout.PropertyField(
                    cabopUseCostAwareAcquisitionProp,
                    new GUIContent("CABOP Use Cost Aware Acquisition")
                );
                EditorGUILayout.PropertyField(
                    cabopUpdateRuleProp,
                    new GUIContent("CABOP Update Rule")
                );
                EditorGUILayout.PropertyField(
                    cabopEnableCostBudgetProp,
                    new GUIContent(
                        "CABOP Enable Cost Budget",
                        "If enabled, CABOP stops when cumulative evaluation cost reaches the configured limit."
                    )
                );
                if (cabopEnableCostBudgetProp.boolValue)
                {
                    EditorGUILayout.PropertyField(
                        cabopMaxCumulativeCostProp,
                        new GUIContent("CABOP Max Cumulative Cost")
                    );
                }

                EditorGUILayout.PropertyField(
                    cabopGroupCostsProp,
                    new GUIContent(
                        "CABOP Group Costs",
                        "Per-group unchanged/swapped/acquired costs for model and realized execution costs."
                    ),
                    true
                );

                int objectiveCount = objectiveList.count;
                int mode = cabopObjectiveModeProp.enumValueIndex;
                bool singleInvalid = mode == (int)BoForUnityManager.CabopObjectiveMode.SingleObjective && objectiveCount != 1;
                bool multiInvalid = mode == (int)BoForUnityManager.CabopObjectiveMode.MultiObjectiveScalarized && objectiveCount < 2;
                if (singleInvalid || multiInvalid)
                {
                    EditorGUILayout.HelpBox(
                        "CABOP mode/objective count mismatch. " +
                        "SingleObjective needs exactly 1 objective; MultiObjectiveScalarized needs at least 2.",
                        MessageType.Warning
                    );
                }
            }

            if (useMetaTaf)
            {
                EditorGUILayout.PropertyField(
                    metaSourceDirProp,
                    new GUIContent(
                        "Meta Source Dir",
                        "Folder with the population models (gp_states/ + trajectories/), relative to " +
                        "StreamingAssets/BOData (or an absolute path). Generate it with meta_train.py."
                    )
                );
                EditorGUILayout.PropertyField(
                    metaRequireSourcesProp,
                    new GUIContent(
                        "Meta Require Sources",
                        "Abort the run when no population model survives frame validation, " +
                        "instead of silently continuing as plain qLogNEHVI (the no-transfer " +
                        "control). Keep this ON for studies."
                    )
                );
                EditorGUILayout.PropertyField(
                    metaWeightModeProp,
                    new GUIContent(
                        "Meta Weight Mode",
                        "TafR: weight sources by objective-wise pairwise ranking agreement with the " +
                        "current user's data (recommended). TafM: weight by meta-feature similarity. " +
                        "TafRPareto: the former Pareto-dominance TafR, kept only as an ablation."
                    )
                );
                EditorGUILayout.PropertyField(
                    metaRhoProp,
                    new GUIContent("Meta Rho", "Epanechnikov kernel bandwidth for source weights.")
                );
                EditorGUILayout.PropertyField(
                    metaTargetWeightProp,
                    new GUIContent("Meta Target Weight", "Weight of the current user's own model in the blend.")
                );
                EditorGUILayout.PropertyField(
                    metaWarmupItersProp,
                    new GUIContent(
                        "Meta Warmup Iters",
                        "Number of initial optimization suggestions driven by the population models alone."
                    )
                );
                EditorGUILayout.PropertyField(
                    metaDecayStartIterProp,
                    new GUIContent(
                        "Meta Decay Start Iter",
                        "Iteration after which population influence starts to decay (d1 in Liao et al., CHI '24)."
                    )
                );
                EditorGUILayout.PropertyField(
                    metaDecayRateProp,
                    new GUIContent(
                        "Meta Decay Rate",
                        "Per-iteration decay of population influence (d2). 0 disables the decay — " +
                        "ablation only: without decay, sources never hand control back and final " +
                        "hypervolume drops below plain multi-objective BO."
                    )
                );

                int metaObjectiveCount = objectiveList.count;
                if (metaObjectiveCount < 2)
                {
                    EditorGUILayout.HelpBox(
                        "MetaTAF is multi-objective: configure at least 2 objectives.",
                        MessageType.Warning
                    );
                }
                if (warmStartProp != null && warmStartProp.boolValue)
                {
                    EditorGUILayout.HelpBox(
                        "MetaTAF does not support Warm Start (population models are its transfer " +
                        "mechanism). Disable Warm Start or switch the backend.",
                        MessageType.Error
                    );
                }
                EditorGUILayout.HelpBox(
                    "Sources whose parameter/objective definitions (names, bounds, minimize flags) do " +
                    "not exactly match this study are skipped at runtime. Requires the openbo package; " +
                    "see docs/meta-taf-student-guide.md.",
                    MessageType.Info
                );
            }

            if (useDbo)
            {
                EditorGUILayout.PropertyField(
                    dboSpatialKernelProp,
                    new GUIContent(
                        "DBO Spatial Kernel",
                        "Covariance over the design parameters. Rbf (squared exponential with ARD) " +
                        "matches the reference DBO implementation."
                    )
                );
                EditorGUILayout.PropertyField(
                    dboAlphaParameterizationProp,
                    new GUIContent(
                        "DBO Alpha Parameterization",
                        "How the temporal decay rate is fitted. Decay reproduces the reference " +
                        "implementation; Direct behaves better when drift is fast."
                    )
                );
                EditorGUILayout.PropertyField(
                    dboInitialAlphaProp,
                    new GUIContent(
                        "DBO Initial Alpha",
                        "Starting decay rate before fitting, strictly below 1. 0.99 matches the " +
                        "reference; the fitted value per iteration is logged to " +
                        "DboDiagnosticsPerEvaluation.csv."
                    )
                );
                if (!dboStationaryBaselineProp.boolValue && dboInitialAlphaProp.floatValue >= 1f)
                {
                    EditorGUILayout.HelpBox(
                        "DBO Initial Alpha must be below 1: alpha can never be fitted away from exactly 1, " +
                        "so the run would be stationary BO. Use 0.99, or enable DBO Stationary Baseline.",
                        MessageType.Error
                    );
                }
                EditorGUILayout.PropertyField(
                    dboExplorationRatioProp,
                    new GUIContent(
                        "DBO Exploration Ratio",
                        "Re-search with inflated variance when the acquisition collapses onto a point " +
                        "the model is already sure about. 0 disables (plain EI)."
                    )
                );
                EditorGUILayout.PropertyField(
                    dboAcquisitionTimeOffsetProp,
                    new GUIContent(
                        "DBO Acquisition Time Offset",
                        "0 scores candidates at the current time (reference behaviour); 1 scores them " +
                        "at the time they will actually be evaluated."
                    )
                );
                EditorGUILayout.PropertyField(
                    dboValidationEveryProp,
                    new GUIContent(
                        "DBO Validation Every",
                        "Every N iterations apply the model's best estimate instead of an exploratory " +
                        "point, making optimisers comparable. 0 disables."
                    )
                );
                if (dboValidationEveryProp.intValue > 0)
                {
                    EditorGUILayout.PropertyField(
                        dboValidationConfidenceProp,
                        new GUIContent(
                            "DBO Validation Confidence",
                            "Tail probability of the validation upper confidence bound " +
                            "(0.01 ≈ mean + 2.33 sd)."
                        )
                    );
                    EditorGUILayout.PropertyField(
                        dboValidationVisitedOnlyProp,
                        new GUIContent(
                            "DBO Validation Visited Only",
                            "Restrict validation candidates to already-evaluated inputs (reference " +
                            "behaviour). Off searches the continuous domain."
                        )
                    );
                }
                EditorGUILayout.PropertyField(
                    dboStationaryBaselineProp,
                    new GUIContent(
                        "DBO Stationary Baseline",
                        "Pin alpha = 1, reducing DBO to plain stationary BO — the ablation/baseline " +
                        "condition for comparisons."
                    )
                );

                int dboObjectiveCount = objectiveList.count;
                if (dboObjectiveCount != 1)
                {
                    EditorGUILayout.HelpBox(
                        "DBO is single-objective: configure exactly 1 objective.",
                        MessageType.Warning
                    );
                }
                EditorGUILayout.HelpBox(
                    "DBO models a cost that drifts while you optimise it (adaptation, learning, " +
                    "fatigue). Watch the fitted alpha in DboDiagnosticsPerEvaluation.csv: near 1.0 " +
                    "for a whole run means the objective did not measurably drift. See " +
                    "Kim & Sergi, IEEE RA-L 2026 (doi 10.1109/LRA.2026.3665072).",
                    MessageType.Info
                );
            }

            DrawContextualOptimizationSettings(useCabop || useMetaTaf || useDbo);

            // ── Optimization Budget (iterations & termination) ──────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Optimization Budget", EditorStyles.boldLabel);

            // Warm start & perfect rating belong to run control / termination
            EditorGUILayout.PropertyField(warmStartProp, new GUIContent("Warm Start",
                "Skip sampling by loading initial data. The saved sampling iteration setting is preserved."));
            EditorGUILayout.PropertyField(perfectRatingActiveProp, new GUIContent("Perfect Rating Active",
                "Terminate early after two perfect ratings in a row."));
            if (perfectRatingActiveProp.boolValue)
            {
                EditorGUILayout.PropertyField(perfectRatingInInitialRoundsProp, new GUIContent(
                    "Allow Perfect Rating in Sampling",
                    "Permit termination during the sampling phase."));
            }

            if (warmStartProp.boolValue)
            {
                EditorGUILayout.PropertyField(initialParametersDataPathProp, new GUIContent("Initial Parameters File"));
                EditorGUILayout.LabelField(initDataPath + "/" + initialParametersDataPathProp.stringValue, EditorStyles.label);
                EditorGUILayout.PropertyField(initialObjectivesDataPathProp, new GUIContent("Initial Objectives File"));
                EditorGUILayout.LabelField(initDataPath + "/" + initialObjectivesDataPathProp.stringValue, EditorStyles.label);
                EditorGUILayout.LabelField(
                    "Provide only the file name. Avoid '_' and ',' in names.",
                    EditorStyles.helpBox
                );
            }

            if (warmStartObjectiveFormatProp != null)
            {
                string format = (warmStartObjectiveFormatProp.stringValue ?? "auto").Trim().ToLowerInvariant();
                int idx = System.Array.IndexOf(WarmStartObjectiveFormatOptions, format);
                if (idx < 0) idx = 0;

                using (new EditorGUI.DisabledScope(!warmStartProp.boolValue))
                {
                    int selected = EditorGUILayout.Popup(
                        new GUIContent(
                            "Warm Start Objective Format",
                            "How warm-start objective CSV values are interpreted: auto/raw/normalized_max/normalized_native."
                        ),
                        idx,
                        WarmStartObjectiveFormatOptions
                    );
                    warmStartObjectiveFormatProp.stringValue = WarmStartObjectiveFormatOptions[selected];
                }
            }

            // Sampling iterations: default 2(d+1) unless user explicitly enables manual edit
            EditorGUILayout.Space();
            using (new EditorGUI.DisabledScope(warmStartProp.boolValue))
            {
                EditorGUILayout.PropertyField(
                    enableSamplingEditProp,
                    new GUIContent("Set Sampling Iterations Manually",
                        "Default is 2·(d+1). Enable to override.")
                );

                int defaultSampling = BoForUnityManager.ComputeRecommendedSamplingIterations(parameterList.count);

                // When manual edit is OFF, keep the default and lock the field.
                if (!warmStartProp.boolValue && !enableSamplingEditProp.boolValue)
                {
                    if (nSamplingIterProp.intValue != defaultSampling)
                        nSamplingIterProp.intValue = defaultSampling;
                }

                if (!enableSamplingEditProp.boolValue)
                {
                    using (new EditorGUI.DisabledScope(true))
                    {
                        EditorGUILayout.IntField(new GUIContent("Sampling Iterations"), nSamplingIterProp.intValue);
                    }
                }
                else
                {
                    // Manual edit ON
                    EditorGUILayout.PropertyField(nSamplingIterProp, new GUIContent("Sampling Iterations"));
                }

                EditorGUILayout.LabelField(
                    "Recommended sampling iterations default: 2 · (d + 1), where d is the number of design parameters.",
                    EditorStyles.helpBox
                );
            }

            EditorGUILayout.PropertyField(nOptimizationIterProp, new GUIContent("Optimization Iterations"));

            // Total iterations = sampling (or 0 with warm start) + optimization
            int sampling = warmStartProp.boolValue ? 0 : Mathf.Max(0, nSamplingIterProp.intValue);
            int optimization = Mathf.Max(0, nOptimizationIterProp.intValue);
            int total = sampling + optimization;
            totalIterationsProp.intValue = total;

            EditorGUILayout.LabelField("Total Iterations", total.ToString(CultureInfo.InvariantCulture), EditorStyles.boldLabel);
            EditorGUILayout.LabelField(
                "Total = effective Sampling Iterations + Optimization Iterations. Warm start uses 0 sampling iterations without changing the saved sampling setting.",
                EditorStyles.helpBox
            );

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Iteration Progression", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(
                iterationAdvanceModeProp,
                new GUIContent(
                    "Iteration Advance Mode",
                    "Choose how the next iteration starts: Next Button, External Signal (call RequestNextIteration), or Automatic."
                )
            );
            if ((BoForUnityManager.IterationAdvanceMode)iterationAdvanceModeProp.enumValueIndex ==
                BoForUnityManager.IterationAdvanceMode.Automatic)
            {
                EditorGUILayout.PropertyField(
                    automaticAdvanceDelaySecProp,
                    new GUIContent("Automatic Advance Delay (s)", "Delay before auto-starting the next iteration.")
                );
            }
            EditorGUILayout.PropertyField(
                reloadSceneOnIterationAdvanceProp,
                new GUIContent(
                    "Reload Scene On Advance",
                    "If disabled, the manager will not reload the active scene when advancing to the next iteration."
                )
            );

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Final Design Round", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(
                enableFinalDesignRoundProp,
                new GUIContent(
                    "Enable Final Design Round",
                    "After optimization ends, select one final design from the observation CSV and run one last evaluation round without BO updates."
                )
            );
            if (enableFinalDesignRoundProp.boolValue)
            {
                EditorGUILayout.PropertyField(
                    finalDesignDistanceEpsilonProp,
                    new GUIContent("Utopia Distance Epsilon", "Tie tolerance for closest-to-utopia selection.")
                );
                EditorGUILayout.PropertyField(
                    finalDesignMaximinEpsilonProp,
                    new GUIContent("Maximin Epsilon", "Tie tolerance for maximin tie-break.")
                );
                EditorGUILayout.PropertyField(
                    finalDesignAggressionEpsilonProp,
                    new GUIContent("Aggression Epsilon", "Tie tolerance for least-aggressive parameter tie-break.")
                );
                EditorGUILayout.LabelField(
                    "This adds one extra participant-facing round (totalIterations + 1). " +
                    "The final round does not send objectives back to Python.",
                    EditorStyles.helpBox
                );
            }

            // ── Model & Algorithm Hyperparameters ───────────────────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Model & Algorithm Hyperparameters", EditorStyles.boldLabel);

            EditorGUILayout.PropertyField(batchSizeProp,     new GUIContent("Batch Size",
                "q evaluations per BO step."));
            EditorGUILayout.PropertyField(numRestartsProp,   new GUIContent("Optimizer Restarts",
                "LBFGS restarts for acquisition optimization."));
            EditorGUILayout.PropertyField(rawSamplesProp,    new GUIContent("Raw Samples",
                "Sobol samples for starting points; must be at least Optimizer Restarts."));
            EditorGUILayout.PropertyField(mcSamplesProp,     new GUIContent("MC Samples",
                "Samples for Monte Carlo acquisition estimates. Default 128: multi-objective suggestions are " +
                "2.6-4.2x faster (2-5 objectives) than with 512, at nearly the same candidates."));
            EditorGUILayout.PropertyField(seedProp,          new GUIContent("Random Seed",
                "Seed for reproducibility. The MetaTAF backend requires 0 or more."));

            // ── GameObject References ───────────────────────────────────────────────
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("GameObject References", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(outputTextProp);
            EditorGUILayout.PropertyField(loadingObjProp);
            if ((BoForUnityManager.IterationAdvanceMode)iterationAdvanceModeProp.enumValueIndex ==
                BoForUnityManager.IterationAdvanceMode.NextButton)
            {
                EditorGUILayout.PropertyField(nextButtonProp, new GUIContent("Next Button"));
            }
            else
            {
                EditorGUILayout.PropertyField(nextButtonProp, new GUIContent("Next Button (Optional)"));
            }
            EditorGUILayout.PropertyField(welcomePanelProp);
            EditorGUILayout.PropertyField(optimizerStatePanelProp);
            if (progressTextProp != null)
            {
                EditorGUILayout.PropertyField(
                    progressTextProp,
                    new GUIContent("Progress Text (Optional)", "Shows \"Iteration x / N\" whenever a new design is ready.")
                );
            }
        }

        private void DrawContextualOptimizationSettings(bool nonBoTorchBackend)
        {
            EditorGUILayout.Space();
            GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(3));
            EditorGUILayout.LabelField("Contextual Optimization (LCE-M GP)", EditorStyles.boldLabel);

            EditorGUILayout.PropertyField(
                contextualOptimizationProp,
                new GUIContent(
                    "Enable Contextual Optimization",
                    "Model observations from multiple contexts (users, devices, environments, ...) with a " +
                    "latent-context-embedding multi-task GP (LCE-M, Feng et al. 2020). Warm-start data from " +
                    "other contexts then informs optimization for the current context."
                )
            );

            if (!contextualOptimizationProp.boolValue)
                return;

            if (nonBoTorchBackend)
            {
                EditorGUILayout.HelpBox(
                    "Contextual optimization is only supported with the BoTorch backend. " +
                    "Switch the Optimizer Backend to BoTorch or disable contextual optimization.",
                    MessageType.Error
                );
            }

            EditorGUILayout.PropertyField(
                contextEmbeddingSourceProp,
                new GUIContent(
                    "Context Embedding Source",
                    "Learned: embeddings are inferred from data. Manual: each context provides its own " +
                    "embedding vector. Image: each context provides an image that Python embeds with an " +
                    "open_clip vision transformer (e.g. ViT-bigG-14 / ViT-G-14)."
                )
            );

            EditorGUILayout.PropertyField(
                currentContextKeyProp,
                new GUIContent(
                    "Current Context Key",
                    "The context this session's observations belong to. Must match one of the context keys below."
                )
            );

            var source = (BoForUnityManager.ContextEmbeddingSource)contextEmbeddingSourceProp.enumValueIndex;
            if (source != BoForUnityManager.ContextEmbeddingSource.Learned)
            {
                EditorGUILayout.PropertyField(
                    normalizeContextEmbeddingsProp,
                    new GUIContent(
                        "Normalize Embeddings",
                        "Recommended: keeps distances between context embeddings in a range the task kernel handles " +
                        "well. Image embeddings are L2-normalized (CLIP convention); Manual embeddings are " +
                        "standardized per feature across contexts, so magnitudes (e.g. ages 25 vs 60) still count."
                    )
                );
            }

            if (source == BoForUnityManager.ContextEmbeddingSource.Image)
            {
                EditorGUILayout.PropertyField(
                    contextEmbeddingModelProp,
                    new GUIContent(
                        "Image Embedding Model",
                        "open_clip model name. 'ViT-bigG-14' is the open_clip release of ViT-G/14 (~10 GB " +
                        "weight download on first use). 'ViT-B-32' is a light-weight alternative."
                    )
                );
                EditorGUILayout.PropertyField(
                    contextEmbeddingPretrainedProp,
                    new GUIContent(
                        "Pretrained Weights Tag",
                        "open_clip pretrained tag matching the model, e.g. 'laion2b_s39b_b160k' for ViT-bigG-14 " +
                        "or 'laion2b_s34b_b79k' for ViT-B-32."
                    )
                );
                EditorGUILayout.HelpBox(
                    "Image embeddings require the optional Python packages 'open_clip_torch' and 'pillow' in the " +
                    "optimizer's Python environment. Embeddings are cached under " +
                    "StreamingAssets/BOData/InitData/ContextEmbeddingCache, so large models only run once per image.",
                    MessageType.Info
                );
            }

            EditorGUILayout.PropertyField(
                contextsProp,
                new GUIContent(
                    "Contexts",
                    "One entry per context. Keys must be unique; the entry order defines the context indices " +
                    "used by the multi-task GP."
                ),
                true
            );

            DrawContextValidationWarnings(source);

            EditorGUILayout.LabelField(
                "Warm-start CSVs may include a 'Context' column that assigns each row to one of the context keys. " +
                "New observations are always assigned to the Current Context Key.",
                EditorStyles.helpBox
            );
        }

        private void DrawContextValidationWarnings(BoForUnityManager.ContextEmbeddingSource source)
        {
            var manager = target as BoForUnityManager;
            if (manager == null || manager.contexts == null)
                return;

            if (manager.contexts.Count == 0)
            {
                EditorGUILayout.HelpBox("Add at least one context entry.", MessageType.Warning);
                return;
            }

            var seen = new HashSet<string>(System.StringComparer.OrdinalIgnoreCase);
            var duplicates = new List<string>();
            bool hasEmptyKey = false;
            int embeddingDim = -1;
            bool embeddingLengthMismatch = false;
            bool missingEmbedding = false;
            bool missingImagePath = false;

            foreach (var entry in manager.contexts)
            {
                if (entry == null || string.IsNullOrWhiteSpace(entry.key))
                {
                    hasEmptyKey = true;
                    continue;
                }

                string key = entry.key.Trim();
                if (!seen.Add(key) && !duplicates.Contains(key))
                    duplicates.Add(key);

                if (source == BoForUnityManager.ContextEmbeddingSource.Manual)
                {
                    int count = entry.embedding?.Count ?? 0;
                    if (count == 0)
                        missingEmbedding = true;
                    else if (embeddingDim < 0)
                        embeddingDim = count;
                    else if (count != embeddingDim)
                        embeddingLengthMismatch = true;
                }
                else if (source == BoForUnityManager.ContextEmbeddingSource.Image &&
                         string.IsNullOrWhiteSpace(entry.imagePath))
                {
                    missingImagePath = true;
                }
            }

            if (hasEmptyKey)
                EditorGUILayout.HelpBox("Every context entry needs a non-empty key.", MessageType.Warning);
            if (duplicates.Count > 0)
                EditorGUILayout.HelpBox("Duplicate context key(s): " + string.Join(", ", duplicates), MessageType.Warning);

            string currentKey = (currentContextKeyProp.stringValue ?? string.Empty).Trim();
            if (string.IsNullOrEmpty(currentKey))
                EditorGUILayout.HelpBox("Set the Current Context Key.", MessageType.Warning);
            else if (!seen.Contains(currentKey))
                EditorGUILayout.HelpBox($"Current Context Key '{currentKey}' does not match any context entry.", MessageType.Warning);

            if (missingEmbedding)
                EditorGUILayout.HelpBox("Manual source: every context needs a non-empty embedding vector.", MessageType.Warning);
            if (embeddingLengthMismatch)
                EditorGUILayout.HelpBox("Manual source: all context embeddings must have the same length.", MessageType.Warning);
            if (missingImagePath)
                EditorGUILayout.HelpBox("Image source: every context needs an image path.", MessageType.Warning);
        }

        /*
        private void DrawServerClientConnectionSettings(BoForUnityManager script)
        {
            EditorGUILayout.LabelField("Server Client Connection for LogFiles", EditorStyles.boldLabel);
            script.setServerClientCommunication(EditorGUILayout.Toggle("Server", script.getServerClientCommunication()));
            EditorGUILayout.Space();

            if (!script.getServerClientCommunication())
            {
                EditorGUILayout.LabelField("Attention! If the server is not used, make sure to select GroupID and LongitudinalID in the Object Parameter Controller before starting.", EditorStyles.helpBox);
            }
            else
            {
                script.setUploadURL(EditorGUILayout.TextField("Upload URL:", originalUploadURL));
                script.setGroupDatabaseName(EditorGUILayout.TextField("File Name GroupID Database:", originalGroupName));
                script.setDownloadURLGroupID(EditorGUILayout.TextField("Download URL GroupID:", originalDownloadURLGroup));
                script.setLongitudinalDatabaseName(EditorGUILayout.TextField("File Name LongitudinalID Database:", originalLongitudinalName));
                script.setDownloadURLLongitudinalID(EditorGUILayout.TextField("Download URL LongitudinalID:", originalDownloadURLLongitudinal));
                script.setLockFileName(EditorGUILayout.TextField("File Name LockFile:", originalLockFileName));
                script.setLockFileUrl(EditorGUILayout.TextField("Download URL Lock File:", originalDownloadURLLock));
            }
        }
        */
        private void BackupServerClientCommunicationValues(BoForUnityManager script)
        {
            /*
            originalUploadURL = script.getUploadURL();
            originalGroupName = script.getGroupDatabaseName();
            originalDownloadURLGroup = script.getDownloadURLGroupID();
            originalLongitudinalName = script.getLongitudinalDatabaseName();
            originalDownloadURLLongitudinal = script.getDownloadURLLongitudinalID();
            originalLockFileName = script.getLockFileName();
            originalDownloadURLLock = script.getLockFileUrl();
            */
        }

        private void DrawParameterListItems(Rect rect, int index, bool isActive, bool isFocused)
        {
            SerializedProperty element = parameterList.serializedProperty.GetArrayElementAtIndex(index);
            SerializedProperty key = element.FindPropertyRelative("key");
            SerializedProperty value = element.FindPropertyRelative("value");

            // Fields within ParameterArgs
            SerializedProperty Value = value.FindPropertyRelative("Value");
            SerializedProperty lowerBound = value.FindPropertyRelative("lowerBound");
            SerializedProperty upperBound = value.FindPropertyRelative("upperBound");
            SerializedProperty cabopGroup = value.FindPropertyRelative("cabopGroup");
            SerializedProperty cabopTolerance = value.FindPropertyRelative("cabopTolerance");
            SerializedProperty cabopPrefabricatedValues = value.FindPropertyRelative("cabopPrefabricatedValues");
            SerializedProperty gatedBy = value.FindPropertyRelative("gatedBy");
            SerializedProperty gateThreshold = value.FindPropertyRelative("gateThreshold");
            SerializedProperty gateNeutral = value.FindPropertyRelative("gateNeutral");
            SerializedProperty gateSharpness = value.FindPropertyRelative("gateSharpness");
            bool showCabopFields = optimizerBackendProp != null &&
                                   (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                                   BoForUnityManager.OptimizerBackend.CABOP;
            bool showBoTorchGateFields = optimizerBackendProp != null &&
                                         (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                                         BoForUnityManager.OptimizerBackend.BoTorch &&
                                         (contextualOptimizationProp == null || !contextualOptimizationProp.boolValue);

            float padding = 1.5f;
            float singleLineHeight = EditorGUIUtility.singleLineHeight;
            float fieldHeight = singleLineHeight + padding;
            float yOffset = rect.y + padding / 2;

            // Draw the key field
            EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), key, GUIContent.none);
            yOffset += fieldHeight;

            // Draw foldout for ParameterArgs
            value.isExpanded = EditorGUI.Foldout(new Rect(rect.x, yOffset, rect.width, singleLineHeight), value.isExpanded, "", true);
            yOffset += fieldHeight;

            if (value.isExpanded)
            {
                EditorGUI.indentLevel++;

                // Draw the existing fields in ParameterArgs
                EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), Value);
                yOffset += fieldHeight;
                EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), lowerBound);
                yOffset += fieldHeight;
                EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), upperBound);
                yOffset += fieldHeight;
                if (showBoTorchGateFields && gatedBy != null)
                {
                    EditorGUI.PropertyField(
                        new Rect(rect.x, yOffset, rect.width, singleLineHeight),
                        gatedBy,
                        new GUIContent("Gated By (Optional)")
                    );
                    yOffset += fieldHeight;
                    if (!string.IsNullOrWhiteSpace(gatedBy.stringValue))
                    {
                        EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), gateThreshold);
                        yOffset += fieldHeight;
                        EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), gateNeutral);
                        yOffset += fieldHeight;
                        EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), gateSharpness);
                        yOffset += fieldHeight;
                    }
                }
                if (showCabopFields)
                {
                    EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), cabopGroup);
                    yOffset += fieldHeight;
                    EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), cabopTolerance);
                    yOffset += fieldHeight;
                    float prefabHeight = EditorGUI.GetPropertyHeight(cabopPrefabricatedValues, true);
                    EditorGUI.PropertyField(
                        new Rect(rect.x, yOffset, rect.width, prefabHeight),
                        cabopPrefabricatedValues,
                        new GUIContent("CABOP Prefabricated Values"),
                        true
                    );
                }

                EditorGUI.indentLevel--;
            }
        }



        private float GetParameterListItemHeight(int index)
        {
            SerializedProperty element = parameterList.serializedProperty.GetArrayElementAtIndex(index);
            SerializedProperty value = element.FindPropertyRelative("value");

            float singleLineHeight = EditorGUIUtility.singleLineHeight;
            float totalHeight = singleLineHeight * 2 + 10f; // Key + Foldout

            if (value.isExpanded)
            {
                totalHeight += singleLineHeight * 3 + 1.5f * 3;
                bool showBoTorchGateFields = optimizerBackendProp != null &&
                                             (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                                             BoForUnityManager.OptimizerBackend.BoTorch &&
                                             (contextualOptimizationProp == null || !contextualOptimizationProp.boolValue);
                if (showBoTorchGateFields)
                {
                    SerializedProperty gatedBy = value.FindPropertyRelative("gatedBy");
                    if (gatedBy != null)
                    {
                        totalHeight += singleLineHeight + 1.5f;
                        if (!string.IsNullOrWhiteSpace(gatedBy.stringValue))
                            totalHeight += (singleLineHeight + 1.5f) * 3;
                    }
                }
                bool showCabopFields = optimizerBackendProp != null &&
                                       (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                                       BoForUnityManager.OptimizerBackend.CABOP;
                if (showCabopFields)
                {
                    SerializedProperty cabopPrefabricatedValues = value.FindPropertyRelative("cabopPrefabricatedValues");
                    totalHeight += singleLineHeight * 2 + 1.5f * 2;
                    totalHeight += EditorGUI.GetPropertyHeight(cabopPrefabricatedValues, true) + 1.5f;
                }
            }

            return totalHeight;
        }



        private void DrawObjectiveListItems(Rect rect, int index, bool isActive, bool isFocused)
        {
            SerializedProperty element = objectiveList.serializedProperty.GetArrayElementAtIndex(index);
            SerializedProperty key = element.FindPropertyRelative("key");
            SerializedProperty value = element.FindPropertyRelative("value");
            SerializedProperty numberOfSubMeasures = value.FindPropertyRelative("numberOfSubMeasures");
            SerializedProperty values = value.FindPropertyRelative("values");
            SerializedProperty lowerBound = value.FindPropertyRelative("lowerBound");
            SerializedProperty upperBound = value.FindPropertyRelative("upperBound");
            SerializedProperty smallerIsBetter = value.FindPropertyRelative("smallerIsBetter");
            SerializedProperty cabopWeight = value.FindPropertyRelative("cabopWeight");
            bool showCabopFields = IsCabopBackendSelected();

            float padding = 5f;
            float singleLineHeight = EditorGUIUtility.singleLineHeight;
            float spacing = EditorGUIUtility.standardVerticalSpacing;
            rect.y += padding / 2;
            float yOffset = rect.y;

            EditorGUI.PropertyField(new Rect(rect.x, yOffset, rect.width, singleLineHeight), key, GUIContent.none);
            yOffset += singleLineHeight + spacing;

            value.isExpanded = EditorGUI.Foldout(
                new Rect(rect.x, yOffset, rect.width, singleLineHeight),
                value.isExpanded,
                "",
                true
            );
            yOffset += singleLineHeight + spacing;

            if (!value.isExpanded)
                return;

            EditorGUI.indentLevel++;
            DrawObjectiveChildProperty(rect, ref yOffset, numberOfSubMeasures);
            DrawObjectiveChildProperty(rect, ref yOffset, values, includeChildren: true);
            DrawObjectiveChildProperty(rect, ref yOffset, lowerBound);
            DrawObjectiveChildProperty(rect, ref yOffset, upperBound);
            DrawObjectiveChildProperty(rect, ref yOffset, smallerIsBetter);
            if (showCabopFields)
            {
                DrawObjectiveChildProperty(rect, ref yOffset, cabopWeight);
            }
            if (IsGoalWeightingSelected())
            {
                DrawObjectiveChildProperty(rect, ref yOffset, value.FindPropertyRelative("goalWeight"));
            }
            EditorGUI.indentLevel--;
        }

        private static void DrawObjectiveChildProperty(
            Rect rect,
            ref float yOffset,
            SerializedProperty property,
            bool includeChildren = false)
        {
            float propertyHeight = EditorGUI.GetPropertyHeight(property, includeChildren);
            EditorGUI.PropertyField(
                new Rect(rect.x, yOffset, rect.width, propertyHeight),
                property,
                includeChildren
            );
            yOffset += propertyHeight + EditorGUIUtility.standardVerticalSpacing;
        }

        private bool IsGoalWeightingSelected()
        {
            return goalWeightingProp != null && goalWeightingProp.boolValue && optimizerBackendProp != null &&
                   (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                   BoForUnityManager.OptimizerBackend.BoTorch;
        }

        private bool IsCabopBackendSelected()
        {
            return optimizerBackendProp != null &&
                   (BoForUnityManager.OptimizerBackend)optimizerBackendProp.enumValueIndex ==
                   BoForUnityManager.OptimizerBackend.CABOP;
        }

        private float GetParameterElementHeight(int index)
        {
            SerializedProperty element = parameterList.serializedProperty.GetArrayElementAtIndex(index);
            float padding = 5;
            return EditorGUIUtility.singleLineHeight + EditorGUI.GetPropertyHeight(element.FindPropertyRelative("value")) + EditorGUIUtility.standardVerticalSpacing + 2 + padding;
        }

        private float GetObjectiveElementHeight(int index)
        {
            SerializedProperty element = objectiveList.serializedProperty.GetArrayElementAtIndex(index);
            SerializedProperty value = element.FindPropertyRelative("value");
            float padding = 5f;
            float spacing = EditorGUIUtility.standardVerticalSpacing;
            float totalHeight = padding + (EditorGUIUtility.singleLineHeight + spacing) * 2;

            if (value.isExpanded)
            {
                totalHeight += GetObjectiveChildPropertyHeight(value, "numberOfSubMeasures") + spacing;
                totalHeight += GetObjectiveChildPropertyHeight(value, "values", includeChildren: true) + spacing;
                totalHeight += GetObjectiveChildPropertyHeight(value, "lowerBound") + spacing;
                totalHeight += GetObjectiveChildPropertyHeight(value, "upperBound") + spacing;
                totalHeight += GetObjectiveChildPropertyHeight(value, "smallerIsBetter") + spacing;

                if (IsCabopBackendSelected())
                {
                    totalHeight += GetObjectiveChildPropertyHeight(value, "cabopWeight") + spacing;
                }
                if (IsGoalWeightingSelected())
                {
                    totalHeight += GetObjectiveChildPropertyHeight(value, "goalWeight") + spacing;
                }
            }

            return totalHeight;
        }

        private static float GetObjectiveChildPropertyHeight(
            SerializedProperty value,
            string propertyName,
            bool includeChildren = false)
        {
            return EditorGUI.GetPropertyHeight(value.FindPropertyRelative(propertyName), includeChildren);
        }
    }
}
