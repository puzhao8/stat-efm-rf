import ee
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project="dhi-wetlands-403206")

# ---------------------------------------------------------------------
# Bayesian smoothing (translated)
# ---------------------------------------------------------------------
def bayesian_smoothing(prob_bands_img):
    # PARAMETERS
    alpha = 1.0       # weight on likelihood
    beta = 0.5        # weight on neighborhood prior
    kernelRadius = 2  # neighborhood radius in pixels
    iterations = 1    # number of iterative updates

    kernel = ee.Kernel.square(radius=kernelRadius)

    def bayes_update(likelihood, prior, alphaVal, betaVal):
        eps = 1e-8
        L = likelihood.add(eps).pow(alphaVal)
        P = prior.add(eps).pow(betaVal)
        post = L.multiply(P)
        # Sum across bands to normalize
        denom = post.reduce(ee.Reducer.sum())
        return post.divide(denom)

    # Iterate updates
    iter_list = ee.List.sequence(1, iterations)

    def _iterate_step(i, prev):
        prev = ee.Image(prev)
        local_prior = prev.reduceNeighborhood(
            reducer=ee.Reducer.mean(),
            kernel=kernel
        )
        return bayes_update(prev, local_prior, alpha, beta)

    smoothed_prob = ee.Image(iter_list.iterate(_iterate_step, prob_bands_img))

    # Hard classification via argmax
    as_array = smoothed_prob.toArray()
    smoothed_class = as_array.arrayArgmax().arrayGet([0]).rename('classification')

    return {
        'classification': smoothed_class,
        'probability': smoothed_prob
    }

def get_stat_rf():
    #gee code: https://code.earthengine.google.com/ac3f531dd534636b1e8468903e1df32b
    label_band = 'gww_label'

    # ---------------------------------------------------------------------
    # Filter points and quick peek
    # ---------------------------------------------------------------------
    points_stat = ee.FeatureCollection("projects/global-wetland-watch/assets/sampled_points/Italy_grid_20km_min2K_sampled_points_with_stat_features_wwpi")
    points_stat = points_stat.filter(ee.Filter.neq('gww_label', 35))

    if False: # merge 21, 25, 28 -> 28 surfacw water
        points_stat = ee.FeatureCollection(points_stat).remap(
            [0, 1,2,3,4,6,11,12,13,17,21,23,25,26,27,28,29,32,33,34], 
            [0, 1,2,3,4,6,11,12,13,17,28,23,28,26,27,28,28,32,33,34], 
            label_band
        )

    # ---------------------------------------------------------------------
    # Country filter (unused later, but kept as in JS)
    # ---------------------------------------------------------------------
    FAO = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
    country = FAO.filter(ee.Filter.eq('ADM0_NAME', 'Italy'))


    # ---------------------------------------------------------------------
    # Load feature stack, keep first 30 bands
    # ---------------------------------------------------------------------
    input = ee.ImageCollection("projects/global-wetland-watch/assets/features/stat").mosaic()
    bandNames = input.bandNames().slice(0, 30)

    wwpi = ee.Image("projects/global-wetland-watch/assets/eo4wi/WWPI_2018_010m_it_32632_V1_0").rename('wwpi')
    # waw = ee.Image("projects/global-wetland-watch/assets/eo4wi/waw_20m_italy")
    # waw = waw.updateMask(waw.lt(10)).unmask(-1).rename('waw')

    input = input.addBands(wwpi)
    bandNames = bandNames.add("wwpi")
    input = input.select(bandNames)

    # ---------------------------------------------------------------------
    # Include SWF feature (JS had if(true))
    # ---------------------------------------------------------------------
    if True:
        from download.swf import get_full_swf
        swf = get_full_swf()
        swf = swf.updateMask(input.select(0).selfMask())
        input = input.addBands(swf.rename('swf'))
        bandNames = bandNames.add('swf')

    # ---------------------------------------------------------------------
    # Add extra samples for a specific region/class (JS had if(true))
    # ---------------------------------------------------------------------
    if False:
        points_addon = input.sample(
            region=forested_wetlands,
            scale=10,
            projection='EPSG:4326',
            numPixels=1000,
            seed=42,
            dropNulls=True,
            tileScale=4,
            geometries=True
        ).map(lambda f: f.set({'fused_label': 13, 'gww_label': 13}))

        # If you want to actually use them, uncomment the next line:
        points_stat = points_stat.merge(points_addon)

    # ---------------------------------------------------------------------
    # Prepare class labels and names (for probability band naming)
    # ---------------------------------------------------------------------
    target_class = points_stat.aggregate_array(label_band).distinct().sort()

    def _mk_name(el):
        el = ee.Number(el).int()
        return ee.String('class_').cat(el.format())  # "class_<int>"

    unique_class = target_class.map(_mk_name)

    # print('target_class:', target_class.getInfo())
    # print('unique_class:', unique_class.getInfo())

    # ---------------------------------------------------------------------
    # Train Random Forest
    # ---------------------------------------------------------------------
    classifier = ee.Classifier.smileRandomForest(
        numberOfTrees=150, minLeafPopulation=5
    ).train(
        features=points_stat,
        classProperty='gww_label',
        inputProperties=bandNames
    )

    # ---------------------------------------------------------------------
    # Predictions and multi-probabilities
    # ---------------------------------------------------------------------
    preds = input.classify(classifier)
    probs = input.classify(classifier.setOutputMode('MULTIPROBABILITY'))

    # Name probability bands with class_* labels
    probBands = probs.toArray().arrayFlatten([unique_class])
    # print('probability band names:', probBands.bandNames().getInfo())

    smoothed = bayesian_smoothing(probBands)
    smoothedClass = smoothed['classification']

    # Map indices [0..len-1] back to actual target_class codes
    idx_list = ee.List.sequence(0, ee.List(target_class).size().subtract(1))
    smoothedClass = smoothedClass.remap(idx_list, target_class)

    return preds, smoothedClass


def get_efm_rf():

    #gee code: https://code.earthengine.google.com/ac3f531dd534636b1e8468903e1df32b
    label_band = 'gww_label'

    # ---------------------------------------------------------------------
    # Filter points and quick peek
    # ---------------------------------------------------------------------
    points_stat = ee.FeatureCollection("projects/global-wetland-watch/assets/sampled_points/Italy_grid_20km_min2K_sampled_points_with_efm_features")
    points_stat = points_stat.filter(ee.Filter.neq('gww_label', 35))

    if False:
      points_efm = ee.FeatureCollection(points_efm).remap(
            [0, 1,2,3,4,6,11,12,13,17,21,23,25,26,27,28,29,32,33,34], 
            [0, 1,2,3,4,6,11,12,13,17,28,23,28,26,27,28,28,32,33,34], 
            label_band)

    # ---------------------------------------------------------------------
    # Country filter (unused later, but kept as in JS)
    # ---------------------------------------------------------------------
    FAO = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
    country = FAO.filter(ee.Filter.eq('ADM0_NAME', 'Italy'))


    # ---------------------------------------------------------------------
    # Load feature stack, keep first 30 bands
    # ---------------------------------------------------------------------
    # input = ee.ImageCollection("projects/global-wetland-watch/assets/features/stat").mosaic()
    input = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate('2022-01-01', '2023-01-01').mosaic()
    bandNames = input.bandNames()

    # ---------------------------------------------------------------------
    # Include SWF feature (JS had if(true))
    # ---------------------------------------------------------------------
    if False:
        from download.swf import get_full_swf
        swf = get_full_swf()
        swf = swf.updateMask(input.select(0).selfMask())
        input = input.addBands(swf.rename('swf'))
        bandNames = bandNames.add('swf')

    # ---------------------------------------------------------------------
    # Add extra samples for a specific region/class (JS had if(true))
    # ---------------------------------------------------------------------
    if False:
        points_addon = input.sample(
            region=forested_wetlands,
            scale=10,
            projection='EPSG:4326',
            numPixels=1000,
            seed=42,
            dropNulls=True,
            tileScale=4,
            geometries=True
        ).map(lambda f: f.set({'fused_label': 13, 'gww_label': 13}))

        # If you want to actually use them, uncomment the next line:
        points_stat = points_stat.merge(points_addon)

    # ---------------------------------------------------------------------
    # Prepare class labels and names (for probability band naming)
    # ---------------------------------------------------------------------
    target_class = points_stat.aggregate_array(label_band).distinct().sort()

    def _mk_name(el):
        el = ee.Number(el).int()
        return ee.String('class_').cat(el.format())  # "class_<int>"

    unique_class = target_class.map(_mk_name)

    # print('target_class:', target_class.getInfo())
    # print('unique_class:', unique_class.getInfo())

    # ---------------------------------------------------------------------
    # Train Random Forest
    # ---------------------------------------------------------------------
    classifier = ee.Classifier.smileRandomForest(
        numberOfTrees=150, minLeafPopulation=5
    ).train(
        features=points_stat,
        classProperty='gww_label',
        inputProperties=bandNames
    )

    # ---------------------------------------------------------------------
    # Predictions and multi-probabilities
    # ---------------------------------------------------------------------
    preds = input.classify(classifier)
    probs = input.classify(classifier.setOutputMode('MULTIPROBABILITY'))

    # Name probability bands with class_* labels
    probBands = probs.toArray().arrayFlatten([unique_class])
    # print('probability band names:', probBands.bandNames().getInfo())

    smoothed = bayesian_smoothing(probBands)
    smoothedClass = smoothed['classification']

    # Map indices [0..len-1] back to actual target_class codes
    idx_list = ee.List.sequence(0, ee.List(target_class).size().subtract(1))
    smoothedClass = smoothedClass.remap(idx_list, target_class)

    return preds, smoothedClass
